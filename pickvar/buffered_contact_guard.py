"""Candidate-only, exact-frame pose checks for sequential file VAR.

No pose interpolation is treated as evidence of a racket strike. A second
decoder is opened lazily and closed by the pipeline; at most three frames
per candidate are inferred, with a small per-analysis cache.
"""
from collections import OrderedDict
import math

import cv2

from .bounce_v81 import final_paddle_flag, player_flag, volley_flag, temporal_paddle_flag
from .contact_context import result_poses


RACKET_REASONS = frozenset((
    "near_observed_racket_contact", "low_racket_proximity",
    "temporal_racket_proximity", "possible_volley", "hand_proximity",
    "possible_powered_stroke", "near_observed_hit", "occluded_hand_or_paddle",
))


def explicit_racket_reason(reason):
    # An overlapping generic deferred proposal is NOT positive evidence.
    prefix = "overlapping_v81_deferred:"
    if isinstance(reason, str) and reason.startswith(prefix):
        reason = reason[len(prefix):]
    return isinstance(reason,str) and reason in RACKET_REASONS


def explicit_floor_rejection(reason):
    if isinstance(reason,str):
        reason=reason.removeprefix("overlapping_v81_deferred:")
    return reason=="above_floor_limit"


class BufferedContactGuard:
    def __init__(self, video, model, fps, width, height, *, device=None,
                 imgsz=960, check=None, reader=None, require_exact=False):
        self.video, self.model, self.fps = video, model, float(fps)
        self.scale = max(width, height)/1280.
        self.device, self.imgsz = device, int(imgsz)
        self.check = check or (lambda: None)
        self.reader = reader
        self.require_exact=bool(require_exact)
        self.cap = None
        self.cache = OrderedDict()

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.cache.clear()

    def _read_frames(self, frames):
        if self.reader is not None:
            return self.reader(frames)
        if self.cap is None:
            self.cap = cv2.VideoCapture(str(self.video))
        if not self.cap.isOpened() or not self.cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0]):
            return {}
        wanted = set(frames)
        images = {}
        for f in range(frames[0], frames[-1]+1):
            self.check()
            ok, image = self.cap.read()
            if not ok:
                break
            # Don't assign pose to the wrong source frame after a failed seek.
            pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
            if pos > 0 and abs(pos-(f+1)) > .5:
                break
            if f in wanted:
                images[f] = image
        return images

    def _poses(self, frame, images):
        if frame in self.cache:
            self.cache.move_to_end(frame)
            return self.cache[frame]
        image = images.get(frame)
        if image is None or self.model is None:
            return []
        self.check()
        kwargs = dict(imgsz=self.imgsz, conf=.35, verbose=False, max_det=100, half=False)
        if self.device is not None:
            kwargs['device'] = self.device
        r = self.model.predict(image, **kwargs)[0]
        poses = result_poses(r)
        self.cache[frame] = poses
        while len(self.cache) > 96:
            self.cache.popitem(last=False)
        return poses

    def __call__(self, event, players, ball, events, spans):
        point = event.get('image_xy')
        if point is None or self.model is None:
            return 'ground_pose_unavailable' if self.require_exact else None
        f = int(round(event.get('ground_frame') if event.get('ground_frame') is not None else event['frame_exact']))
        span = next((s for s in spans or []
                     if s['start'] <= f <= s['end'] and
                     s.get('scene_id',0) == event.get('scene_id',0)), None)
        if span is None:
            return 'ground_pose_unavailable' if self.require_exact else None
        radius = max(1, round(.033*self.fps))
        # Search in the scene only; no pose can leak across a camera cut.
        left, right = max(span['start'],f-radius), min(span['end'],f+radius)
        # Every settled candidate gets an exact-frame check (even if the
        # relevant player was missed by the sparse tracker). Nearby people
        # trigger two additional pose observations, never a box-only veto.
        local_people = [p for k in range(left,right+1) for p in players.get(k,[])
                        if p.get('bbox') is not None]
        def nearby(p):
            x1,y1,x2,y2 = p['bbox']
            h = max(1.,y2-y1)
            return math.hypot(max(x1-point[0],0,point[0]-x2),
                              max(y1-point[1],0,point[1]-y2)) <= .65*h
        close_to_tracked = not local_people or any(nearby(p) for p in local_people)

        candidate = dict(event,frame=f)
        indices = sorted(set((left,f,right)))
        missing = [k for k in indices if k not in self.cache]
        images = self._read_frames(missing) if missing else {}
        if self.require_exact and f not in self.cache and f not in images:
            return 'ground_pose_unavailable'
        exact = self._poses(f, images)
        reason = final_paddle_flag(candidate,exact,events,self.scale,self.fps)
        if reason:
            return reason
        if volley_flag(candidate,exact,self.scale) is not None:
            return 'possible_volley'
        reason,_ = player_flag(candidate,exact,{int(p['f']):p for p in ball},self.scale)
        if reason:
            return reason
        # A blurred/occluded wrist at impact can be supported on both sides.
        # Never substitute a single old pose or infer a hit from a bbox alone.
        if left < f < right and (close_to_tracked or any(nearby(dict(bbox=b)) for b,_,_ in exact)):
            poses = {f:exact,left:self._poses(left,images),right:self._poses(right,images)}
            return temporal_paddle_flag(candidate,poses,events,self.scale,self.fps)
        return None
