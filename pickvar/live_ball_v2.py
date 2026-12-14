"""Bám bóng + phát hiện nảy/đánh theo thời gian thực: mỗi frame đến là xử lý ngay, không nhìn trước tương lai.

Khác bản offline (`run_pipeline`) ở ba điểm:
  1. Chọn bóng chính từng frame bằng điểm số trên cửa sổ gần nhất + quán tính (hysteresis), thay cho quy hoạch
     động toàn clip.
  2. Sự kiện được tính lại trên cửa sổ trượt ngắn; một cú nảy chỉ có thể xác nhận sau khi có vài điểm đo SAU nó,
     nên phát ra 2 bước: `provisional` (sớm, có thể dịch nhẹ/biến mất) rồi `confirmed` (đủ điểm sau).
  3. Đường hiển thị lấy từ cửa sổ gần nhất, làm mượt từng đoạn giữa các sự kiện.

Dùng:
    engine = LiveBallEngine(Config(fps=fps, width=W), court_poly=corners_or_None)
    out = engine.push(frame_index, [(x, y, conf), ...], players=pose_dict_or_None)
    out['ball']        # điểm bóng hiện tại: state 'det' (đo) | 'pred' (dự đoán Kalman, chỉ hiển thị) | None
    out['trail']       # [(f, x, y, state)] vài trăm ms gần nhất, đã làm mượt
    out['events']      # sự kiện MỚI ở lượt này (type, frame_exact, image_xy, status='provisional'|'confirmed')
    engine.predict_roi()   # (cx, cy, bán_kính) vùng nên quét ở frame kế tiếp (để cắt ROI cho detector)
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .ball_track_v2 import Config, MultiBallTracker, _court_weight_fn, _track_weight, detect_events, smooth_for_display


class _View:
    """Cửa sổ nhìn vào các điểm gần nhất của một track để chấm điểm."""

    def __init__(self, pts):
        self.pts = pts


class LiveBallEngine:
    def __init__(self, cfg: Config, court_poly=None, window_s=1.6, event_interval_s=0.10, confirm_points=5,
                 score_points=14, switch_ratio=1.5, max_pred_frames=3, outside_weight=0.10, handover_bonus=2.5, min_score=2.0):
        self.cfg = cfg
        self.tracker = MultiBallTracker(cfg)
        base = _court_weight_fn(court_poly)
        self.cw = (lambda x, y: 1.0 if base(x, y) >= 1.0 else outside_weight) if court_poly is not None else base
        self.handover_bonus = handover_bonus
        self.min_score = min_score
        self.window = max(2 * cfg.min_piece + 2, round(window_s * cfg.fps))
        self.event_interval = max(1, round(event_interval_s * cfg.fps))
        self.confirm_points = confirm_points
        self.score_points = score_points
        self.switch_ratio = switch_ratio
        self.max_pred = max_pred_frames
        self.path = deque(maxlen=int(3 * self.window))
        self.main_id = None
        self.seg = 0
        self._last_measured = None          # (f, x, y) của điểm đo cuối trong path
        self._last_event_run = -10 ** 9
        self.events = []                    # sự kiện đã phát (dict, status cập nhật theo thời gian)
        self.last_f = None

    # ------------------------------------------------------------------ chọn bóng chính
    def _score(self, t):
        pts = t.pts[-self.score_points:]
        return _track_weight(_View(pts), self.cfg, self.cw) if len(pts) >= self.cfg.confirm_hits else 0.0

    def _choose_main(self, f):
        live = [t for t in self.tracker.tracks if not t.dead and t.hits >= self.cfg.confirm_hits]
        scores = {t.id: self._score(t) for t in live}
        # Bóng đang giữ phải còn được đo gần đây; track chỉ "dự đoán" lâu thì mất ưu thế.
        for t in live:
            scores[t.id] *= max(0.2, 1.0 - 0.15 * t.misses)
        # Nối tiếp: sau cú đánh/nảy track cũ đứt và track mới còn ngắn; track mới bắt đầu ngay gần chỗ bóng chính vừa
        # mất là cùng một quả bóng, không phải bóng khác dài hơn ở sân bên cạnh.
        if self._last_measured is not None:
            lf, lx, ly = self._last_measured
            reach = 3.0 * max(20.0, self.cfg.gate_px * self.cfg.tscale) * self.cfg.scale
            for t in live:
                t0 = t.pts[0]
                if t.id != self.main_id and lf - 2 <= t0[0] <= lf + self.cfg.link_gap + 4 \
                        and math.hypot(t0[1] - lx, t0[2] - ly) <= reach:
                    scores[t.id] *= self.handover_bonus
        best = max(live, key=lambda t: scores[t.id], default=None)
        if best is None or scores[best.id] < self.min_score:
            self.main_id = None
            return None
        cur = next((t for t in live if t.id == self.main_id), None)
        if cur is not None and scores[cur.id] > 0 and scores[best.id] < self.switch_ratio * scores[cur.id]:
            return cur
        self.main_id = best.id
        return best

    # ------------------------------------------------------------------ vòng lặp chính
    def push(self, f, dets, players=None):
        cfg = self.cfg
        self.last_f = f
        self.tracker.update(f, dets)
        track = self._choose_main(f)
        ball = None
        if track is not None:
            tf, x, y, c = track.pts[-1]
            if tf == f:                                              # được đo ở frame này
                gap = f - self._last_measured[0] if self._last_measured else None
                jump = math.hypot(x - self._last_measured[1], y - self._last_measured[2]) if self._last_measured else 0.0
                if self._last_measured is None or gap > cfg.link_gap + 1 or jump > 3.0 * max(20.0, cfg.gate_px * cfg.tscale) * cfg.scale:
                    self.seg += 1 if self.path else 0
                ball = dict(f=f, x=x, y=y, conf=c, state="det", seg=self.seg, t=f / cfg.fps, track=track.id)
                self.path.append(ball)
                self._last_measured = (f, x, y)
            elif track.misses <= self.max_pred:                      # hiển thị tạm theo Kalman, KHÔNG làm bằng chứng
                px, py = track.kf.s[:2]
                ball = dict(f=f, x=float(px), y=float(py), conf=0.0, state="pred", seg=self.seg, t=f / cfg.fps, track=track.id)
        new_events = []
        if f - self._last_event_run >= self.event_interval or (ball and ball["state"] == "det" and not self.events):
            new_events = self._update_events(f, players)
            self._last_event_run = f
        return dict(f=f, ball=ball, trail=self.trail(), events=new_events, all_events=list(self.events))

    # ------------------------------------------------------------------ sự kiện
    def _update_events(self, f, players):
        cfg = self.cfg
        pts = [p for p in self.path if p["f"] >= f - self.window]
        if len(pts) < 2 * cfg.min_piece:
            return []
        found = detect_events(pts, cfg, players)
        emitted = []
        for e in found:
            after = sum(1 for p in pts if p["f"] > e["frame_exact"] and p["seg"] == self._seg_at(pts, e["frame_exact"]))
            status = "confirmed" if after >= self.confirm_points else "provisional"
            old = next((o for o in self.events if abs(o["frame_exact"] - e["frame_exact"]) <= max(2.0, 0.12 * cfg.fps)), None)
            if old is None:
                e = dict(e, status=status, first_seen_f=f, confirmed_f=f if status == "confirmed" else None)
                self.events.append(e)
                emitted.append(e)
            elif old["status"] != "confirmed":
                # Cùng một sự kiện: cập nhật vị trí/thời điểm theo dữ liệu mới, nâng cấp trạng thái khi đủ điểm.
                old.update(frame_exact=e["frame_exact"], frame=e["frame"], image_xy=e["image_xy"], t=e["t"],
                           type=e["type"], confidence=e["confidence"], features=e["features"])
                if status == "confirmed":
                    old.update(status="confirmed", confirmed_f=f)
                    emitted.append(old)
        # Cú "provisional" biến mất khi có thêm dữ liệu (nhiễu) thì thu hồi.
        keep = []
        for o in self.events:
            if o["status"] == "provisional" and f - o["first_seen_f"] > 2 * self.confirm_points + 4 \
                    and not any(abs(o["frame_exact"] - e["frame_exact"]) <= max(2.0, 0.12 * cfg.fps) for e in found):
                o["status"] = "retracted"
            keep.append(o)
        self.events = [o for o in keep if o["status"] != "retracted"]
        return emitted

    @staticmethod
    def _seg_at(pts, t):
        prev = [p for p in pts if p["f"] <= t]
        return prev[-1]["seg"] if prev else pts[0]["seg"]

    # ------------------------------------------------------------------ hiển thị / ROI
    def trail(self, seconds=0.5):
        if self.last_f is None:
            return []
        lo = self.last_f - round(seconds * self.cfg.fps)
        pts = [p for p in self.path if p["f"] >= lo]
        if len(pts) < 2:
            return [(p["f"], p["x"], p["y"], "det") for p in pts]
        evs = [e for e in self.events if e["status"] != "retracted"]
        return smooth_for_display(pts, evs, self.cfg, max_fill=self.cfg.link_gap)

    def predict_roi(self, min_radius=48.0, max_radius=240.0):
        """Vùng cần quét ở frame kế tiếp: tâm = dự đoán Kalman của bóng chính; bán kính tăng theo tốc độ và số frame hụt."""
        track = next((t for t in self.tracker.tracks if t.id == self.main_id and not t.dead), None)
        if track is None:
            return None
        x, y, vx, vy = track.kf.s
        speed = math.hypot(vx, vy)
        r = (min_radius + 1.5 * speed) * (1.0 + 0.3 * min(track.misses, 5)) * self.cfg.scale
        return float(x + vx), float(y + vy), float(min(max_radius * self.cfg.scale, r))
