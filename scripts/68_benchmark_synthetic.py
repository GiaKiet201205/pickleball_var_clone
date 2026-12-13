"""So sánh pipeline cũ (BallTracker + events.compute_events) với v2 trên rally MÔ PHỎNG vật lý.

Đây chỉ là kiểm tra logic thuật toán (có thiếu sót ở bước theo dõi/phát hiện nảy hay không);
KHÔNG phải số đo độ chính xác trên video thật. Đo thật: dùng data/bounce_labels_recovered.csv.

    python scripts/68_benchmark_synthetic.py --trials 30
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pickvar.config import load_config                       # noqa: E402
from pickvar.tracker import BallTracker, finalize_track      # noqa: E402
from pickvar.events import compute_events                    # noqa: E402
from dataclasses import fields
from pickvar import ball_track_v2 as v2                      # noqa: E402

W, H, FPS = 1280, 720, 30.0
G, R_BALL = 9.81, 0.037
CFG_OVERRIDES = {}


# ------------------------------------------------------------ camera
class Camera:
    def __init__(self, pos=(0, -12.5, 6.0), target=(0, 2.0, 0.0), f=1050.0):
        self.c = np.array(pos, float)
        fwd = np.array(target, float) - self.c
        self.fwd = fwd / np.linalg.norm(fwd)
        self.right = np.cross(self.fwd, [0, 0, 1.0])
        self.right /= np.linalg.norm(self.right)
        self.down = np.cross(self.fwd, self.right)
        self.f = f

    def project(self, P):
        d = np.asarray(P, float) - self.c
        z = d @ self.fwd
        return np.array([W / 2 + self.f * (d @ self.right) / z, H / 2 + self.f * (d @ self.down) / z])


# ------------------------------------------------------------ vật lý rally
def simulate_rally(rng, duration, x_offset=0.0):
    """Trả về (hàm vị trí theo thời gian, bounce_times, hit_times). Rơi tự do + nảy đàn hồi + ma sát."""
    segs, bounces, hits = [], [], []
    t = rng.uniform(0.2, 0.8)
    side = rng.choice([-1, 1])
    pos = np.array([rng.uniform(-2, 2), side * 6.5, 0.9])
    hits.append(t)
    while t < duration:
        tx, ty = rng.uniform(-2.5, 2.5), -side * rng.uniform(1.5, 5.5)
        T = rng.uniform(0.55, 0.95)
        vxy = (np.array([tx, ty]) - pos[:2]) / T
        vz = (0.5 * G * T * T - (pos[2] - R_BALL)) / T
        v = np.array([vxy[0], vxy[1], vz])
        volley = rng.random() < 0.25
        if volley:
            zv = rng.uniform(1.0, 1.4)
            # thời điểm đi xuống qua độ cao zv
            a, b, c = -0.5 * G, vz, (pos[2] - zv)
            Tcut = (-b - math.sqrt(max(b * b - 4 * a * c, 0))) / (2 * a)
            segs.append((t, pos.copy(), v.copy(), Tcut))
            pos = pos + v * Tcut + np.array([0, 0, -0.5 * G * Tcut ** 2])
            t += Tcut
            hits.append(t)
            side = -side
            continue
        segs.append((t, pos.copy(), v.copy(), T))
        t += T
        bounces.append(t)
        landing = pos + v * T + np.array([0, 0, -0.5 * G * T * T])
        landing[2] = R_BALL
        vzf = vz - G * T
        e, mu = rng.uniform(0.62, 0.78), rng.uniform(0.8, 0.92)
        v2_ = np.array([v[0] * mu, v[1] * mu, -e * vzf])
        apex = v2_[2] ** 2 / (2 * G)
        zh = min(rng.uniform(0.7, 1.0), 0.6 * apex + R_BALL)
        a, b, c = -0.5 * G, v2_[2], (R_BALL - zh)
        Th = (-b - math.sqrt(max(b * b - 4 * a * c, 0))) / (2 * a)
        segs.append((t, landing.copy(), v2_.copy(), Th))
        pos = landing + v2_ * Th + np.array([0, 0, -0.5 * G * Th ** 2])
        t += Th
        hits.append(t)
        side = -side
    def at(tt):
        for t0, p0, v0, d in segs:
            if t0 <= tt <= t0 + d + 1e-9:
                s = tt - t0
                return p0 + v0 * s + np.array([0, 0, -0.5 * G * s * s]) + np.array([x_offset, 0, 0])
        return None
    return at, np.array(bounces), np.array(hits)


# ------------------------------------------------------------ dữ liệu giả lập
def make_trial(rng, duration=12.0, stride_pose=1, distractors=True):
    cam = Camera()
    ball_at, b_t, h_t = simulate_rally(rng, duration)
    other_at, *_ = simulate_rally(rng, duration, x_offset=rng.choice([-1, 1]) * 7.5)
    n = int(duration * FPS)
    phase = rng.uniform(0, 1 / FPS)
    dets, truth, players = {}, {}, {}
    missing = False
    base_players = [np.array(p, float) for p in [(-1.6, -6.2), (1.6, -2.2), (-1.5, 6.2), (1.7, 2.5)]]
    for k in range(n):
        t = k / FPS + phase
        frame_d = []
        P = ball_at(t)
        near_hit = np.min(np.abs(h_t - t)) * FPS < 1.5
        if P is not None:
            uv = cam.project(P + [0, 0, 0])
            if 0 <= uv[0] < W and 0 <= uv[1] < H:
                truth[k] = uv
                missing = (rng.random() < 0.5) if missing else (rng.random() < (0.30 if near_hit else 0.10))
                if not missing:
                    frame_d.append((uv[0] + rng.normal(0, 1.5), uv[1] + rng.normal(0, 1.5), rng.uniform(0.35, 0.9)))
        if distractors:
            frame_d.append((*(cam.project([3.6, -3.0, R_BALL]) + rng.normal(0, .7, 2)), rng.uniform(.5, .8)))   # bóng nằm đất
            Q = other_at(t)
            if Q is not None and rng.random() < 0.85:
                uv = cam.project(Q)
                if 0 <= uv[0] < W and 0 <= uv[1] < H:
                    frame_d.append((uv[0] + rng.normal(0, 1.5), uv[1] + rng.normal(0, 1.5), rng.uniform(.3, .8)))
        if rng.random() < 0.15:
            frame_d.append((rng.uniform(300, 1000), rng.uniform(150, 600), rng.uniform(.05, .4)))               # dương tính giả
        dets[k] = frame_d
        # người chơi + cổ tay
        if k % stride_pose == 0:
            plist = []
            for i, bp in enumerate(base_players):
                feet = cam.project([bp[0], bp[1], 0]); head = cam.project([bp[0], bp[1], 1.8])
                hh = feet[1] - head[1]
                wr = cam.project([bp[0] + .4, bp[1], 1.0])
                if P is not None and near_hit and np.linalg.norm(bp - P[:2]) < 3.0 and abs(bp[1] - P[1]) < 3.5:
                    wr = cam.project(P) + rng.normal(0, 6, 2)
                plist.append(dict(bbox=[feet[0] - .3 * hh, head[1], feet[0] + .3 * hh, feet[1]],
                                  kpts=[[0, 0, 0]] * 9 + [[wr[0], wr[1], .8], [wr[0], wr[1], .8]] + [[0, 0, 0]] * 6))
            players[k] = plist
    court = np.array([cam.project(p) for p in [(-3.05, -6.7, 0), (3.05, -6.7, 0), (3.05, 6.7, 0), (-3.05, 6.7, 0)]])
    return dict(dets=dets, truth=truth, bounces=b_t * FPS - phase * FPS, hits=h_t * FPS - phase * FPS,
                players=players, court=court, n=n)


# ------------------------------------------------------------ đánh giá
def match(pred, gt, tol=2.0):
    """Ghép 1-1 trong ±tol frame (giống bounce_evaluation). Trả về TP, FP, FN, sai số thời gian."""
    from scipy.optimize import linear_sum_assignment
    if not len(pred) or not len(gt):
        return 0, len(pred), len(gt), []
    cost = np.abs(np.subtract.outer(np.asarray(pred, float), np.asarray(gt, float)))
    cost[cost > tol] = 1e6
    r, c = linear_sum_assignment(cost)
    ok = [(i, j) for i, j in zip(r, c) if cost[i, j] < 1e5]
    return len(ok), len(pred) - len(ok), len(gt) - len(ok), [cost[i, j] for i, j in ok]


def run_old(trial, cfg):
    tcfg = cfg["analyze"]["tracker"]
    tr = BallTracker(**tcfg)
    tr.set_frame_size(W, H)
    raw = []
    for k in range(trial["n"]):
        o = tr.update(k, trial["dets"][k])
        if o:
            raw.append(o)
    ball = finalize_track(raw, tcfg["max_interp"], tcfg["min_seg_len"])
    events = compute_events(ball, trial["players"], None, FPS, "side", cfg)
    return ball, [e for e in events if e["type"] == "bounce"]


def run_new(trial, use_court=True):
    c = v2.Config(fps=FPS, width=W, **CFG_OVERRIDES)
    path, events, disp = v2.run_all(trial["dets"], c, trial["court"] if use_court else None, trial["players"])
    return path, events


def track_quality(path, truth, tol=6.0):
    got = {p["f"]: p for p in path}
    vis = [k for k in truth]
    good = sum(1 for k in vis if k in got and math.hypot(got[k]["x"] - truth[k][0], got[k]["y"] - truth[k][1]) <= tol)
    wrong = sum(1 for k in got if k in truth and math.hypot(got[k]["x"] - truth[k][0], got[k]["y"] - truth[k][1]) > tol)
    wrong += sum(1 for k in got if k not in truth)
    return good, len(vis), wrong, len(got)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--stride-pose", type=int, default=1)
    ap.add_argument("--no-distractors", action="store_true")
    ap.add_argument("--cfg", nargs="*", default=[], help="ghi đè Config v2, ví dụ penalty=45 rel_jump=0.6")
    a = ap.parse_args()
    defaults = v2.Config()
    names = {f.name for f in fields(v2.Config)}
    try:
        for entry in a.cfg:
            k, value = entry.split("=", 1)
            if k not in names:
                raise ValueError(f"Unknown Config field: {k}")
            CFG_OVERRIDES[k] = type(getattr(defaults, k))(value)
        v2.Config(**CFG_OVERRIDES)
    except (ValueError, TypeError) as error:
        ap.error(str(error))
    if a.trials < 1 or a.stride_pose < 1:
        ap.error("--trials and --stride-pose must be positive")
    cfg = load_config()
    agg = {k: dict(tp=0, fp=0, fn=0, err=[]) for k in ("old", "new", "new_nocourt")}
    hit_agg = dict(tp=0, fp=0, fn=0, err=[])
    conf = {("bounce", "bounce"): 0, ("bounce", "hit"): 0, ("hit", "bounce"): 0, ("hit", "hit"): 0}
    any_ev = dict(tp=0, fp=0, fn=0)
    tq = {k: [0, 0, 0, 0] for k in agg}
    for s in range(a.trials):
        rng = np.random.default_rng(a.seed0 + s)
        trial = make_trial(rng, stride_pose=a.stride_pose, distractors=not a.no_distractors)
        ball, ev_old = run_old(trial, cfg)
        for name, (path, ev) in {"old": (ball, ev_old), "new": run_new(trial, True), "new_nocourt": run_new(trial, False)}.items():
            pb = [e["frame_exact"] for e in ev if e["type"] == "bounce"]
            tp, fp, fn, err = match(pb, trial["bounces"])
            for k_, v_ in zip(("tp", "fp", "fn"), (tp, fp, fn)):
                agg[name][k_] += v_
            agg[name]["err"] += err
            q = track_quality(path, trial["truth"])
            tq[name] = [x + y for x, y in zip(tq[name], q)]
            if name == "new":
                gt_all = [(t_, "bounce") for t_ in trial["bounces"]] + [(t_, "hit") for t_ in trial["hits"]]
                used = set()
                for e in ev:
                    cand = [(abs(e["frame_exact"] - t_), i, ty) for i, (t_, ty) in enumerate(gt_all) if i not in used and abs(e["frame_exact"] - t_) <= 2]
                    if cand:
                        _, i, ty = min(cand)
                        used.add(i)
                        conf[(ty, e["type"])] += 1
                        any_ev["tp"] += 1
                    else:
                        any_ev["fp"] += 1
                any_ev["fn"] += len(gt_all) - len(used)
                ph = [e["frame_exact"] for e in ev if e["type"] == "hit"]
                tp, fp, fn, err = match(ph, trial["hits"])
                hit_agg["tp"] += tp; hit_agg["fp"] += fp; hit_agg["fn"] += fn; hit_agg["err"] += err
    print(f"{a.trials} rally mô phỏng, pose stride={a.stride_pose}, distractors={not a.no_distractors}")
    print(f"{'':14}{'TP':>5}{'FP':>5}{'FN':>5}{'Prec':>8}{'Rec':>8}{'F1':>8}{'|err|(fr)':>11}{'ball<6px':>10}{'wrong pts':>11}")
    for k, v in agg.items():
        p = v["tp"] / max(1, v["tp"] + v["fp"]); r = v["tp"] / max(1, v["tp"] + v["fn"])
        f1 = 2 * p * r / max(1e-9, p + r)
        g, vis, wrong, tot = tq[k]
        print(f"{k:14}{v['tp']:5}{v['fp']:5}{v['fn']:5}{p:8.2f}{r:8.2f}{f1:8.2f}{np.mean(v['err']) if v['err'] else float('nan'):11.2f}{g / max(1, vis):10.2f}{wrong:11}")
    p = hit_agg["tp"] / max(1, hit_agg["tp"] + hit_agg["fp"]); r = hit_agg["tp"] / max(1, hit_agg["tp"] + hit_agg["fn"])
    tpe = any_ev["tp"]; print(f"v2 phát hiện SỰ KIỆN (không xét loại): TP={tpe} FP={any_ev['fp']} FN={any_ev['fn']} "
          f"Prec={tpe / max(1, tpe + any_ev['fp']):.2f} Rec={tpe / max(1, tpe + any_ev['fn']):.2f}")
    print(f"v2 phân loại (hàng=thật, cột=dự đoán): bounce→bounce {conf[('bounce','bounce')]}, bounce→hit {conf[('bounce','hit')]}, "
          f"hit→bounce {conf[('hit','bounce')]}, hit→hit {conf[('hit','hit')]}")
    print(f"HIT (chỉ v2):  TP={hit_agg['tp']} FP={hit_agg['fp']} FN={hit_agg['fn']} Prec={p:.2f} Rec={r:.2f}")


if __name__ == "__main__":
    main()
