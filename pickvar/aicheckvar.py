"""Local, optional AICheckVAR ONNX inference. No network or video storage."""
import gzip
import logging
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'models' / 'aicheckvar'
FILES = {'court': 'court_detection.onnx', 'ball': 'yolov11n_ball.onnx',
         'pose': 'yolov8n_pose.onnx.gz'}
CHANNELS = {'court': 41, 'ball': 5, 'pose': 56}
_sessions = {}
_lock = threading.Lock()
_log = logging.getLogger(__name__)


def status():
    with _lock:
        return {k: ('ready' if _sessions.get(k) is not None else
                    'failed' if k in _sessions else
                    'cold' if (ROOT / name).is_file() else 'missing')
                for k, name in FILES.items()}


def _session(kind):
    with _lock:
        if kind not in _sessions:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            path = ROOT / FILES[kind]
            source = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else str(path)
            session = ort.InferenceSession(source, options, providers=['CPUExecutionProvider'])
            if (session.get_inputs()[0].shape != [1, 3, 640, 640] or
                    session.get_outputs()[0].shape != [1, CHANNELS[kind], 8400]):
                raise ValueError('Unexpected AICheckVAR model shape')
            _sessions[kind] = session
        return _sessions[kind]


def _predict(kind, frame, threshold):
    """Decode AICheckVAR letterboxed (xywh, score, keypoints...) in image pixels."""
    try:
        session = _session(kind)
        if session is None:
            return []
        h, w = frame.shape[:2]
        scale = 640 / max(h, w)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        dx, dy = (640 - nw) // 2, (640 - nh) // 2
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[dy:dy+nh, dx:dx+nw] = cv2.resize(frame, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255., swapRB=True)
        out = session.run(None, {session.get_inputs()[0].name: blob})[0][0]
        rows = out[:, out[4] >= threshold].T.copy()
        rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 2:4] > 0).all(axis=1)]
        if not len(rows):
            return []
        rows[:, :2] = (rows[:, :2] - [dx, dy]) / scale
        rows[:, 2:4] /= scale
        rows[:, 5::3] = (rows[:, 5::3] - dx) / scale
        rows[:, 6::3] = (rows[:, 6::3] - dy) / scale
        boxes = rows[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), 0., .45)
        return rows[np.asarray(keep, dtype=int).ravel()[:16]].tolist()
    except Exception as exc:
        # A broken optional checkpoint must not interrupt the primary analysis.
        with _lock:
            if _sessions.get(kind, True) is not None:
                _log.warning('AICheckVAR %s unavailable: %s', kind, exc)
            _sessions[kind] = None
        return []


def people(frame):
    h, w = frame.shape[:2]
    result = []
    for x, y, bw, bh, score, *pts in _predict('pose', frame, .4):
        if 0 <= x < w and 0 <= y < h and bh >= 12:
            result.append(dict(bbox=[max(0, x-bw/2), max(0, y-bh/2),
                                     min(w, x+bw/2), min(h, y+bh/2)],
                               conf=score, kpts=np.reshape(pts, (17, 3)).tolist()))
    return result


def balls(frame):
    h, w = frame.shape[:2]
    return [(x, y, score, max(bw, bh)/2)
            for x, y, bw, bh, score in _predict('ball', frame, .22)
            if 0 <= x < w and 0 <= y < h and 1 <= max(bw, bh)/2 <= 50
            and .35 <= bw/bh <= 2.85]


def recover_ball(frame, prediction, players):
    """One bounded rescue near an existing track. Never seed a new trajectory."""
    x, y, gate = prediction
    h, w = frame.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return None
    gate = min(96., max(16., gate))
    radius = int(max(128, 2 * gate))
    left, top = max(0, int(x)-radius), max(0, int(y)-radius)
    crop = frame[top:int(y)+radius, left:int(x)+radius]
    matches = []
    for u, v, score, r in balls(crop):
        u, v = u+left, v+top
        if np.hypot(x-u, y-v) > gate or r > max(10, w*.014):
            continue
        # AICheckVAR leg-zone veto applies only to weak supplemental observations.
        if score < .45 and any(a <= u <= c and b+.65*(d-b) <= v <= d
                               for a, b, c, d in (p['bbox'] for p in players if 'bbox' in p)):
            continue
        matches.append((u, v, score, r))
    return matches[0] if len(matches) == 1 else None


def court(frame):
    from .court_alignment import CourtPaintScore, verify_locked_court
    from .court_detection import DetectedCourt
    rows = _predict('court', frame, .35)
    if not rows:
        return None
    points = np.float32(rows[0][5:]).reshape(12, 3)
    if min(points[[0, 2, 9, 11], 2]) < .25:
        return None
    far = sorted(points[[0, 2], :2], key=lambda p: p[0])
    near = sorted(points[[9, 11], :2], key=lambda p: -p[0])
    corners = np.float32(far + near)
    h, w = frame.shape[:2]
    if (not cv2.isContourConvex(corners) or cv2.contourArea(corners) < .08*w*h
            or min(corners[2:, 1]) - max(corners[:2, 1]) < .2*h
            or corners[2, 0]-corners[3, 0] < corners[1, 0]-corners[0, 0]
            or (corners < 0).any() or (corners >= [w, h]).any()):
        return None
    paint = CourtPaintScore(frame)
    corners, score = paint.refine(corners)
    if not verify_locked_court(frame, corners):
        return None
    return DetectedCourt(corners, float(score), {'aicheckvar': True}, 8.)


def select_weights(cfg):
    """Preserve every installed primary checkpoint and explicit custom path."""
    a = cfg['analyze']
    if not a.get('aicheckvar', {}).get('fallback', False):
        return
    for section, key, default, kind in (
        (a, 'ball_model', 'models/ball_candidate_v2.pt', 'ball'),
        (a, 'pose_model', 'yolo11s-pose.pt', 'pose'),
        (a.get('player', {}), 'person_model', 'yolo11s.pt', 'pose'),
    ):
        if section.get(key) == default and not (ROOT.parents[1] / default).is_file():
            backup = ROOT / FILES[kind]
            if backup.is_file():
                section[key] = str(backup)


class BundledModel:
    """Adapt CPU outputs for existing YOLO callers including V8.2 contact rechecks."""
    def __init__(self, kind):
        self.kind = kind
        self.names = {0: 'person' if kind == 'pose' else 'ball'}
        if _session(kind) is None:
            raise RuntimeError(f'AICheckVAR {kind} failed to initialize')

    def predict(self, frame, conf=.25, max_det=300, **kwargs):
        import torch
        from ultralytics.engine.results import Results
        boxes, poses = [], []
        h, w = frame.shape[:2]
        rows = _predict(self.kind, frame, max(conf, .22 if self.kind == 'ball' else .25))
        if _session(self.kind) is None:
            raise RuntimeError(f'AICheckVAR {self.kind} inference failed')
        for x, y, bw, bh, score, *pts in rows[:max_det]:
            if not (0 <= x < w and 0 <= y < h):
                continue
            if self.kind == 'ball' and (max(bw, bh) > 100 or not .35 <= bw/bh <= 2.85):
                continue
            boxes.append([max(0, x-bw/2), max(0, y-bh/2), min(w, x+bw/2), min(h, y+bh/2), score, 0])
            if pts:
                poses.append(pts)
        keypoints = torch.tensor(poses).reshape(-1, 17, 3) if self.kind == 'pose' else None
        return [Results(frame, path='', names=self.names, boxes=torch.tensor(boxes).reshape(-1, 6),
                        keypoints=keypoints)]


class StillObjects:
    """Per-video AICheckVAR rule, 15 distinct full passes out of the last 60."""
    def __init__(self):
        from collections import deque
        self.history = deque(maxlen=60)

    def observe(self, points):
        self.history.append([(x, y) for x, y, _ in points])

    def stationary(self, x, y):
        return sum(any((u-x)**2 + (v-y)**2 <= 36 for u, v in row)
                   for row in self.history) >= 15
