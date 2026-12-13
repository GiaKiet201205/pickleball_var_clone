"""Theo dõi bóng chính + phát hiện nảy/đánh + làm mượt đường bóng (v2).

Chạy SAU detector (YOLO/TrackNet), THAY cho BallTracker + finalize_track + các detector
nảy rời rạc trong events.py. Đầu vào mỗi frame: [(x, y, conf), ...].

Các bước:
 1. MultiBallTracker  : nhiều track Kalman (vận tốc không đổi) + Hungarian gán detection<->track.
 2. select_main_path  : chọn dãy track tốt nhất không chồng thời gian (quy hoạch động),
                        loại bóng nằm yên / bóng sân bên cạnh (nếu có court_poly).
 3. detect_events     : phân đoạn tối ưu thành các parabol; kiểm tra xung lực tại điểm gãy.
 4. smooth_for_display: SG làm mượt TỪNG ĐOẠN giữa các sự kiện, giữ góc nhọn tại điểm nảy.
Tất cả vận tốc tính bằng px/frame; ngưỡng tự co giãn theo độ phân giải và fps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

INF = 1e6


# ============================================================ cấu hình
@dataclass
class Config:
    fps: float = 30.0
    width: int = 1280
    gate_px: float = 40.0        # bán kính cổng liên kết tại 1280px & 30fps
    init_conf: float = 0.10      # ngưỡng tạo track mới
    min_conf: float = 0.05
    confirm_hits: int = 3
    max_missed: int = 8          # frame; track giữ làm "giả thuyết" lâu hơn tracker cũ (4)
    q: float = 30.0              # phương sai gia tốc của Kalman (px/frame^2)^2
    r: float = 2.0               # nhiễu đo (px)
    static_radius: float = 4.0   # track nằm yên trong bán kính này = bóng nằm đất/logo
    link_gap: int = 4            # nối 2 track thành 1 đoạn nếu hụt <= N frame
    # --- phát hiện sự kiện (phân đoạn tối ưu: mỗi đoạn bay = 1 parabol)
    penalty: float = 45.0        # phạt mỗi điểm gãy, đơn vị sigma^2 (~BIC cho 6 tham số)
    min_piece: int = 4           # số điểm đo tối thiểu của 1 đoạn bay
    max_piece: int = 45          # số điểm tối đa của 1 đoạn (tăng tốc DP)
    min_jump_px: float = 2.0     # |dv| tối thiểu (px/frame, tại 1280px/30fps)
    rel_jump: float = 0.3        # |dv| phải >= rel_jump * tốc độ ảnh (loại điểm gãy giả do mô hình parabol lệch phối cảnh)
    meet_sigma: float = 3.0      # 2 parabol phải gặp nhau tại điểm gãy (sai lệch <= meet_sigma*sigma + 0.4*tốc độ)
    sg_window: int = 7           # cửa sổ Savitzky-Golay khi làm mượt hiển thị

    def __post_init__(self):
        for name in ("fps", "width", "gate_px", "q", "r", "penalty", "meet_sigma", "static_radius"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("confirm_hits", "max_missed", "link_gap", "min_piece", "max_piece", "sg_window"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.confirm_hits < 1 or self.min_piece < 3 or self.max_piece < 2 * self.min_piece:
            raise ValueError("Require confirm_hits >= 1, min_piece >= 3, max_piece >= 2*min_piece")
        if self.sg_window < 3 or self.sg_window % 2 == 0:
            raise ValueError("sg_window must be odd and >= 3")
        if not 0 <= self.min_conf <= self.init_conf <= 1:
            raise ValueError("Require 0 <= min_conf <= init_conf <= 1")
        if any(not math.isfinite(v) or v < 0 for v in (self.min_jump_px, self.rel_jump)):
            raise ValueError("Jump thresholds must be finite and nonnegative")

    @property
    def scale(self):
        return max(self.width, 1) / 1280.0

    @property
    def tscale(self):
        return 30.0 / max(self.fps, 1.0)


# ============================================================ Kalman
class _KF:
    def __init__(self, x, y, q, r):
        self.s = np.array([x, y, 0.0, 0.0])
        self.P = np.diag([r * r, r * r, 400.0, 400.0])
        self.q, self.R = q, np.eye(2) * r * r
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    def predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        g = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * self.q
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = g
        Q[np.ix_([1, 3], [1, 3])] = g
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + Q

    def update(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.s = self.s + K @ (np.asarray(z, float) - self.H @ self.s)
        self.P = (np.eye(4) - K @ self.H) @ self.P


class _Track:
    _ids = 0

    def __init__(self, f, det, cfg):
        _Track._ids += 1
        self.id = _Track._ids
        self.kf = _KF(det[0], det[1], cfg.q, cfg.r)
        self.kf_f = f
        self.pts = [(f, float(det[0]), float(det[1]), float(det[2]))]
        self.hits, self.misses, self.dead = 1, 0, False


# ============================================================ 1. tracker nhiều bóng
class MultiBallTracker:
    """Giữ NHIỀU track cùng lúc; mỗi frame giải bài toán gán tối ưu toàn cục bằng Hungarian."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tracks: list[_Track] = []
        self._g0 = max(20.0, cfg.gate_px * cfg.tscale) * cfg.scale

    def _nms(self, dets, radius=2.5):
        keep = []
        for d in sorted(dets, key=lambda d: -d[2]):
            if all(math.hypot(d[0] - k[0], d[1] - k[1]) > radius * self.cfg.scale for k in keep):
                keep.append(d)
        return keep

    def update(self, f, dets):
        cfg = self.cfg
        dets = self._nms([d for d in dets if all(math.isfinite(v) for v in d[:3])
                          and cfg.min_conf <= d[2] <= 1])
        live = [t for t in self.tracks if not t.dead]
        for t in live:
            t.kf.predict(max(1, f - t.kf_f))
            t.kf_f = f
        matches = {}
        if live and dets:
            cost = np.full((len(live), len(dets)), INF)
            for i, t in enumerate(live):
                px, py, vx, vy = t.kf.s
                speed = math.hypot(vx, vy)
                gate = (self._g0 * 2.5 if t.hits < 2 else self._g0 + 0.5 * speed)
                gate *= 1.0 + 0.3 * min(t.misses, 5)
                for j, d in enumerate(dets):
                    dist = math.hypot(d[0] - px, d[1] - py)
                    if dist <= gate:
                        cost[i, j] = dist / gate + 0.5 * (1.0 - d[2])
            rows, cols = linear_sum_assignment(cost)
            matches = {int(i): int(j) for i, j in zip(rows, cols) if cost[i, j] < INF / 2}
        for i, t in enumerate(live):
            if i in matches:
                d = dets[matches[i]]
                t.kf.update(d[:2])
                t.pts.append((f, float(d[0]), float(d[1]), float(d[2])))
                t.hits += 1
                t.misses = 0
            else:
                t.misses += 1
                if t.misses > cfg.max_missed or (t.hits < cfg.confirm_hits and t.misses > 2):
                    t.dead = True
        used = set(matches.values())
        for j, d in enumerate(dets):
            if j not in used and d[2] >= cfg.init_conf:
                self.tracks.append(_Track(f, d, cfg))

    def run(self, det_by_frame: dict[int, list]):
        """Chạy offline: det_by_frame {frame: [(x,y,conf),...]}; trả về mọi track."""
        if not det_by_frame:
            return self.tracks
        for f in range(min(det_by_frame), max(det_by_frame) + 1):
            self.update(f, det_by_frame.get(f, []))
        return self.tracks


# ============================================================ 2. chọn bóng chính
def _court_weight_fn(court_poly, margin=1.35, lift=0.25):
    """Vùng nhận bóng = sân phóng to + nâng lên phía trên (bóng bay cao); ngoài vùng chỉ giảm trọng số."""
    if court_poly is None:
        return lambda x, y: 1.0
    poly = np.asarray(court_poly, float)
    c = poly.mean(axis=0)
    poly = c + (poly - c) * margin
    top = poly[:, 1] <= np.median(poly[:, 1])
    poly[top, 1] -= lift * (poly[:, 1].max() - poly[:, 1].min())
    ang = np.arctan2(poly[:, 1] - poly[:, 1].mean(), poly[:, 0] - poly[:, 0].mean())
    poly = poly[np.argsort(ang)]

    def inside(x, y):
        p = np.array([x, y])
        cr = []
        for k in range(len(poly)):
            e, d = poly[(k + 1) % len(poly)] - poly[k], p - poly[k]
            cr.append(e[0] * d[1] - e[1] * d[0])
        return all(v >= 0 for v in cr) or all(v <= 0 for v in cr)

    return lambda x, y: 1.0 if inside(x, y) else 0.25


def _track_weight(t, cfg, cw):
    pts = np.array(t.pts)
    n = len(pts)
    if n < cfg.confirm_hits:
        return 0.0
    xy = pts[:, 1:3]
    if n >= 6 and np.max(np.linalg.norm(xy - np.median(xy, axis=0), axis=1)) < cfg.static_radius * cfg.scale:
        return 0.0                                   # bóng nằm yên / logo
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(pts[:, 0])
    if not len(steps):
        return 0.0
    if steps.mean() < 1.5 * cfg.scale * cfg.tscale:  # gần như không chuyển động
        return 0.0
    court = np.mean([cw(x, y) for x, y in xy])
    return float(np.sum(0.5 + pts[:, 3]) * court)


def select_main_path(tracks, cfg: Config, court_poly=None):
    """Quy hoạch động: chọn tập track KHÔNG CHỒNG thời gian có tổng trọng số lớn nhất."""
    cw = _court_weight_fn(court_poly)
    items = []
    for t in tracks:
        w = _track_weight(t, cfg, cw)
        if w > 0:
            items.append((t.pts[0][0], t.pts[-1][0], w, t))
    items.sort(key=lambda it: it[1])
    ends = [it[1] for it in items]
    dp, take = [0.0] * (len(items) + 1), [None] * (len(items) + 1)
    prev = []
    for j, it in enumerate(items):
        lo, hi = 0, j
        while lo < hi:
            m = (lo + hi) // 2
            lo, hi = (m + 1, hi) if ends[m] < it[0] else (lo, m)
        prev.append(lo)
        with_it = it[2] + dp[lo]
        dp[j + 1], take[j + 1] = (with_it, True) if with_it > dp[j] else (dp[j], False)
    chosen, j = [], len(items)
    while j > 0:
        if take[j]:
            chosen.append(items[j - 1][3])
            j = prev[j - 1]
        else:
            j -= 1
    chosen.sort(key=lambda t: t.pts[0][0])
    path, seg, last = [], 0, None
    for t in chosen:
        if last is not None:
            gap = t.pts[0][0] - last[0]
            jump = math.hypot(t.pts[0][1] - last[1], t.pts[0][2] - last[2])
            if gap > cfg.link_gap + 1 or jump > 3.0 * max(20.0, cfg.gate_px * cfg.tscale) * cfg.scale:
                seg += 1
        for f, x, y, c in t.pts:
            if path and f - path[-1]["f"] > cfg.link_gap + 1 and path[-1]["seg"] == seg:
                seg += 1
            path.append(dict(f=f, x=x, y=y, conf=c, state="det", seg=seg, t=f / cfg.fps))
        last = t.pts[-1]
    return path


# ============================================================ 3. sự kiện nảy / đánh
def _noise_sigma(f, x, y, cfg):
    """Ước lượng nhiễu đo bằng sai phân bậc 3 (MAD, bền với điểm gãy)."""
    vals = []
    for a in (x, y):
        ok = (f[3:] - f[:-3] == 3)
        d3 = a[3:] - 3 * a[2:-1] + 3 * a[1:-2] - a[:-3]
        d3 = d3[ok]
        if len(d3) >= 5:
            vals.append(1.4826 * np.median(np.abs(d3 - np.median(d3))) / math.sqrt(20.0))
    s = float(np.mean(vals)) if vals else 1.5 * cfg.scale
    return max(s, 0.7 * cfg.scale)


def _contact_proximity(pt, players, frame, scale):
    """1.0 nếu cổ tay/vợt trong tầm với, 0.5 nếu bóng nằm trong nửa trên thân người, 0 nếu không có ai."""
    if not players:
        return 0.0
    keys = [k for k in players if abs(k - frame) <= 3]
    if not keys:
        return 0.0
    key = min(keys, key=lambda k: abs(k - frame))
    score = 0.0
    for p in players[key]:
        a, b, c, d = p["bbox"]
        h = max(d - b, 1.0)
        reach = max(25.0 * scale, 0.30 * h)
        for i in (9, 10):
            k = p.get("kpts", [])
            if len(k) > i and k[i][2] >= 0.3 and math.hypot(pt[0] - k[i][0], pt[1] - k[i][1]) <= reach:
                return 1.0
        if a - .1 * (c - a) <= pt[0] <= c + .1 * (c - a) and b - .1 * h <= pt[1] <= b + .65 * h:
            score = max(score, 0.5)
    return score


def _quad_fit(f, x, y, i, j):
    """Khớp parabol (x(t), y(t)) cho điểm i..j; trả về (tâm_t, hệ_số_x, hệ_số_y, SSE)."""
    t0 = float(np.mean(f[i:j + 1]))
    s = f[i:j + 1] - t0
    A = np.stack([np.ones_like(s), s, s * s], 1)
    cx = np.linalg.lstsq(A, x[i:j + 1], rcond=None)[0]
    cy = np.linalg.lstsq(A, y[i:j + 1], rcond=None)[0]
    sse = float(np.sum((A @ cx - x[i:j + 1]) ** 2) + np.sum((A @ cy - y[i:j + 1]) ** 2))
    return t0, cx, cy, sse


def _eval(fit, t):
    t0, cx, cy, _ = fit
    s = t - t0
    pos = np.array([cx[0] + cx[1] * s + cx[2] * s * s, cy[0] + cy[1] * s + cy[2] * s * s])
    vel = np.array([cx[1] + 2 * cx[2] * s, cy[1] + 2 * cy[2] * s])
    return pos, vel


def _partition(f, x, y, beta, cfg):
    """Phân đoạn tối ưu (optimal partitioning): chia dãy điểm thành các đoạn parabol,
    cực tiểu tổng SSE + beta*(số điểm gãy). Trả về chỉ số bắt đầu của mỗi đoạn."""
    n = len(f)
    F = np.full(n + 1, np.inf)
    F[0] = -beta
    arg = [0] * (n + 1)
    cache = {}
    for j in range(1, n + 1):
        for i in range(max(0, j - cfg.max_piece), j - cfg.min_piece + 1):
            if not np.isfinite(F[i]):
                continue
            key = (i, j - 1)
            if key not in cache:
                cache[key] = _quad_fit(f, x, y, i, j - 1)[3]
            v = F[i] + cache[key] + beta
            if v < F[j]:
                F[j], arg[j] = v, i
    starts, j = [], n
    while j > 0:
        starts.append(arg[j])
        j = arg[j]
    return sorted(starts)


def detect_events(path, cfg: Config, players=None, penalty=None):
    """Trả về danh sách sự kiện cùng định dạng events.py (type, frame, frame_exact, image_xy, ...)."""
    out = []
    segs = {}
    for p in path:
        segs.setdefault(p["seg"], []).append(p)
    for seg in segs.values():
        seg = sorted(seg, key=lambda p: p["f"])
        if len(seg) < 2 * cfg.min_piece:
            continue
        f = np.array([p["f"] for p in seg], float)
        x = np.array([p["x"] for p in seg])
        y = np.array([p["y"] for p in seg])
        sigma = _noise_sigma(f, x, y, cfg)
        # Source timestamps matter for variable-frame-rate recordings. Fits use
        # physical time in nominal frame units; published indices stay original.
        times = np.array([p.get("t", p["f"] / cfg.fps) for p in seg], float)
        clock = (times - times[0]) * cfg.fps if np.all(np.diff(times) > 0) else f - f[0]
        starts = _partition(clock, x, y, (cfg.penalty if penalty is None else penalty) * sigma ** 2, cfg)
        bounds = starts + [len(f)]
        for k in range(1, len(starts)):
            a0, b0, b1 = bounds[k - 1], bounds[k], bounds[k + 1]
            A, B = _quad_fit(clock, x, y, a0, b0 - 1), _quad_fit(clock, x, y, b0, b1 - 1)
            U = _quad_fit(clock, x, y, a0, b1 - 1)
            ts = np.linspace(clock[b0 - 1], clock[b0], max(3, int((clock[b0] - clock[b0 - 1]) / .05) + 1))
            gap = [np.linalg.norm(_eval(A, t)[0] - _eval(B, t)[0]) for t in ts]
            tb = float(ts[int(np.argmin(gap))])
            (pa, va), (pb, vb) = _eval(A, tb), _eval(B, tb)
            dv = vb - va
            jump = float(np.hypot(*dv))
            speed = max(np.hypot(*va), np.hypot(*vb))
            if jump < cfg.min_jump_px * cfg.scale * cfg.tscale or jump < cfg.rel_jump * speed:
                continue
            if min(gap) > cfg.meet_sigma * sigma + 0.4 * speed:   # 2 đoạn không gặp nhau = nhảy ID/nhiễu, không phải sự kiện
                continue
            stat = (U[3] - A[3] - B[3]) / sigma ** 2
            sample = float(np.interp(tb, clock, f))
            r = dict(tb=sample, pos=tuple((pa + pb) / 2), vin=tuple(va), vout=tuple(vb), dv=dv, stat=stat,
                     n=(b0 - a0, b1 - b0), jump=jump)
            event = _classify(r, cfg, players, sigma)
            event.update(t=float(np.interp(sample, f, times)), seg=seg[0]["seg"])
            out.append(event)
    return sorted(out, key=lambda e: e["frame_exact"])


def _classify(r, cfg, players, sigma):
    dvx, dvy = r["dv"]
    vin_x = r["vin"][0]
    # Nảy = xung lực THẲNG ĐỨNG hướng lên (ảnh: dv_y < 0), thành phần ngang chỉ đổi nhẹ (ma sát/xoáy).
    up_kick = dvy < -max(1.5 * cfg.scale * cfg.tscale, 3 * sigma)
    vertical = abs(dvx) <= 0.6 * abs(dvy) + 0.3 * abs(vin_x) + 2 * sigma
    bounce_like = up_kick and vertical
    prox = _contact_proximity(r["pos"], players, int(round(r["tb"])), cfg.scale)
    if prox >= 1.0:
        kind, why = "hit", "wrist_near_ball"
    elif bounce_like:
        kind, why = "bounce", "vertical_upward_impulse"
    else:
        kind, why = "hit", "non_vertical_velocity_change"
    conf = "high" if r["stat"] > 120 and min(r["n"]) >= 6 else "medium" if r["stat"] > 60 else "low"
    if kind == "bounce" and prox == 0.5:
        conf = "low" if conf == "low" else "medium"
    return dict(type=kind, source="kink_fit_v2", reason=why, player_id=None,
                frame=int(round(r["tb"])), frame_exact=round(r["tb"], 2),
                t=r["tb"] / cfg.fps, image_xy=[round(r["pos"][0], 1), round(r["pos"][1], 1)], confidence=conf,
                features=dict(stat=round(r["stat"], 1), dv=[round(dvx, 2), round(dvy, 2)],
                              vin=[round(v, 2) for v in r["vin"]], vout=[round(v, 2) for v in r["vout"]],
                              sigma_px=round(sigma, 2), player_proximity=prox))


# ============================================================ 4. làm mượt để hiển thị
def smooth_for_display(path, events, cfg: Config, max_fill=4):
    """SG từng đoạn giữa các sự kiện; chèn đỉnh gãy tại thời điểm nảy/đánh để đường bóng có góc nhọn.
    Trả về [(f_float, x, y, state)] — state 'det' (có đo), 'fill' (nội suy khuyết ngắn), 'vertex' (đỉnh sự kiện)."""
    if not isinstance(max_fill, int) or max_fill < 0:
        raise ValueError("max_fill must be a nonnegative integer")
    out = {}
    segs = {}
    for p in path:
        segs.setdefault(p["seg"], []).append(p)
    for seg_id, points in segs.items():
        points = sorted(points, key=lambda p: p["f"])
        # Split before filtering: distant measurements must not influence even
        # the visible ends of a missing interval.
        blocks = [[]]
        for p in points:
            if blocks[-1] and p["f"] - blocks[-1][-1]["f"] - 1 > max_fill:
                blocks.append([])
            blocks[-1].append(p)
        for block in blocks:
            f = np.array([p["f"] for p in block], float)
            xy = np.array([[p["x"], p["y"]] for p in block], float)
            evs = sorted((e for e in events if e.get("seg", seg_id) == seg_id
                          and f[0] < e["frame_exact"] < f[-1]), key=lambda e: e["frame_exact"])
            anchors = [(f[0], xy[0])] + [(e["frame_exact"], np.asarray(e["image_xy"])) for e in evs] + [(f[-1], xy[-1])]
            if len(f) == 1:
                out[float(f[0])] = (float(f[0]), *map(float, xy[0]), "det")
                continue
            measured = set(f)
            for (lo, left), (hi, right) in zip(anchors, anchors[1:]):
                mask = (f > lo) & (f < hi)
                ff = np.r_[lo, f[mask], hi]
                coords = np.vstack([left, xy[mask], right])
                grid = np.arange(math.ceil(lo), math.floor(hi) + 1, dtype=float)
                gx = np.interp(grid, ff, coords[:, 0])
                gy = np.interp(grid, ff, coords[:, 1])
                w = min(cfg.sg_window, len(grid) if len(grid) % 2 else len(grid) - 1)
                if w >= 3:
                    gx, gy = savgol_filter(gx, w, 2), savgol_filter(gy, w, 2)
                for g, px, py in zip(grid, gx, gy):
                    out[float(g)] = (float(g), float(px), float(py), "det" if g in measured else "fill")
            # Pin vertices AFTER smoothing on both sides, including integer
            # vertices, so duplicate frame keys cannot overwrite the corner.
            for e in evs:
                g = float(e["frame_exact"])
                out[g] = (g, *map(float, e["image_xy"]), "vertex")
    return [out[f] for f in sorted(out)]


def to_legacy_ball(path):
    """Chuyển sang định dạng `ball` của pipeline cũ (f,x,y,conf,state,seg,t) để dùng chung overlay/pipeline."""
    return [dict(p) for p in path]


def run_all(det_by_frame, cfg: Config, court_poly=None, players=None, frame_times=None):
    """Tiện ích một dòng: detections -> (path, events, display)."""
    _Track._ids = 0
    tracks = MultiBallTracker(cfg).run(det_by_frame)
    path = select_main_path(tracks, cfg, court_poly)
    if frame_times:
        for point in path:
            point["t"] = frame_times.get(point["f"], point["t"])
    events = detect_events(path, cfg, players)
    return path, events, smooth_for_display(path, events, cfg)


def run_pipeline(det_by_frame, cfg, spans, players=None, court_by_frame=None, frame_times=None):
    """Batch adapter: isolate camera cuts and keep display points out of evidence.

    `court_by_frame` contains full court polygons, not near-half polygons.
    The replay API uses integer frame keys; fractional vertices are snapped only
    for display. Event timing and measured coordinates are never snapped.
    """
    import bisect

    ball, events, display = [], [], []
    next_seg = 0
    frame_times = frame_times or {}
    court_by_frame = court_by_frame or {}
    ordered = sorted(det_by_frame)
    for span in spans:
        lo = bisect.bisect_left(ordered, span["start"])
        hi = bisect.bisect_right(ordered, span["end"])
        frames = ordered[lo:hi]
        if not frames:
            continue
        polygon = next((court_by_frame[f] for f in frames if court_by_frame.get(f) is not None), None)
        path, evs, _ = run_all({f: det_by_frame[f] for f in frames}, cfg, polygon, players, frame_times)
        for p in path:
            p["seg"] += next_seg
        for e in evs:
            e["seg"] += next_seg
        if path:
            next_seg = path[-1]["seg"] + 1
        ball.extend(path)
        events.extend(evs)
        groups = {}
        for p in path:
            groups.setdefault(p["seg"], []).append(p)
        for seg, points in groups.items():
            measured = {p["f"]: p for p in points}
            ff = [p["f"] for p in points]
            tt = [p["t"] for p in points]
            replay = {}
            smoothed = smooth_for_display(points, evs, cfg, max_fill=cfg.link_gap)
            # Fractional vertices take precedence over the integer sample they
            # share after snapping to the replay API's frame grid.
            for f, x, y, state in sorted(smoothed, key=lambda p: p[3] == "vertex"):
                sample = int(round(f))
                replay[sample] = dict(f=sample, x=x, y=y, seg=seg,
                    t=float(frame_times.get(sample, np.interp(sample, ff, tt))),
                    conf=measured.get(sample, {}).get("conf", 0.0),
                    state="det" if sample in measured else "interp", display_only=True,
                    display_vertex=state == "vertex")
            display.extend(replay[f] for f in sorted(replay))
    return ball, sorted(events, key=lambda e: e["frame_exact"]), display
