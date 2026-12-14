"""So sánh chế độ LIVE (nhân quả: chỉ dùng frame đã đến) giữa tracker legacy và LiveBallEngine trên rally mô phỏng.

Đo thêm: độ trễ phát hiện sự kiện (từ lúc bóng chạm đất tới lúc app có thể hiện dấu) và khả năng chịu việc server
bỏ frame (inference chậm). Mô phỏng chỉ kiểm tra logic thuật toán, không thay cho nhãn video thật.

    python scripts/71_benchmark_live_v2.py --trials 30 --seed0 100 --drop 0.0
    python scripts/71_benchmark_live_v2.py --trials 30 --seed0 100 --drop 0.5
"""
import argparse
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("bench68", ROOT / "scripts" / "68_benchmark_synthetic.py")
b68 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b68)

from pickvar.ball_track_v2 import Config, run_all                              # noqa: E402
from pickvar.config import load_config                                          # noqa: E402
from pickvar.events import compute_events                                       # noqa: E402
from pickvar.live_ball_v2 import LiveBallEngine                                 # noqa: E402
from pickvar.tracker import BallTracker, finalize_track                         # noqa: E402

W, H, FPS = b68.W, b68.H, b68.FPS


def nearest_players(players, f):
    keys = [k for k in players if abs(k - f) <= 3]
    return {k: players[k] for k in keys}


def run_legacy_live(trial, cfg, frames):
    tc = cfg["analyze"]["tracker"]
    tr = BallTracker(**tc)
    tr.set_frame_size(W, H)
    raw, out, last = [], {}, None
    for k in frames:
        dt = 1.0 if last is None else float(k - last)
        last = k
        p = tr.update(k, trial["dets"][k], dt=dt)
        if p:
            raw.append(p)
            out[k] = p
    path = finalize_track(raw, tc["max_interp"], tc["min_seg_len"])
    events = compute_events(path, trial["players"], None, FPS, "side", cfg)     # sau khi xem cả clip: cận trên cho legacy
    return out, [e for e in events if e["type"] == "bounce"]


ENGINE_KW = {}


def run_live(trial, frames, use_court=True):
    eng = LiveBallEngine(Config(fps=FPS, width=W), court_poly=trial["court"] if use_court else None, **ENGINE_KW)
    out, ms = {}, []
    for k in frames:
        t0 = time.perf_counter()
        r = eng.push(k, trial["dets"][k], players=nearest_players(trial["players"], k))
        ms.append((time.perf_counter() - t0) * 1000)
        if r["ball"]:
            out[k] = r["ball"]
    return out, eng.events, ms


def coverage(out, truth, tol=6.0):
    det = {k: p for k, p in out.items() if p.get("state", "det") == "det"}
    pred = {k: p for k, p in out.items() if p.get("state") == "pred"}
    hit = sum(1 for k in truth if k in det and math.hypot(det[k]["x"] - truth[k][0], det[k]["y"] - truth[k][1]) <= tol)
    wrong = sum(1 for k, p in det.items() if k not in truth or math.hypot(p["x"] - truth[k][0], p["y"] - truth[k][1]) > tol)
    return hit, len(truth), wrong, len(det), len(pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--drop", type=float, default=0.0, help="xác suất server bỏ một frame (inference chậm)")
    ap.add_argument("--no-court", action="store_true")
    ap.add_argument("--eng", nargs="*", default=[], help="tham số LiveBallEngine, ví dụ switch_ratio=2 handover_bonus=4")
    a = ap.parse_args()
    ENGINE_KW.update({k: float(v) for k, v in (kv.split("=") for kv in a.eng)})
    cfg = load_config()
    names = ("legacy_live", "v2_live")
    agg = {n: dict(tp=0, fp=0, fn=0, hit=0, vis=0, wrong=0, det=0, pred=0) for n in names}
    lat, conf_lat, ms_all, errs = [], [], [], []
    for s in range(a.trials):
        rng = np.random.default_rng(a.seed0 + s)
        trial = b68.make_trial(rng, stride_pose=6)
        keep = [k for k in range(trial["n"]) if rng.random() >= a.drop]
        truth = {k: v for k, v in trial["truth"].items() if k in keep}
        gt_b = [g for g in trial["bounces"] if int(round(g)) in set(keep)]
        res = {}
        out, ev = run_legacy_live(trial, cfg, keep)
        res["legacy_live"] = (out, [e["frame_exact"] for e in ev])
        out, events, ms = run_live(trial, keep, not a.no_court)
        ms_all += ms
        bounces = [e for e in events if e["type"] == "bounce"]
        res["v2_live"] = (out, [e["frame_exact"] for e in bounces])
        for n in names:
            out, pb = res[n]
            tp, fp, fn, err = b68.match(pb, gt_b)
            g = agg[n]
            g["tp"] += tp; g["fp"] += fp; g["fn"] += fn
            h, v, w_, d, p = coverage(out, truth)
            g["hit"] += h; g["vis"] += v; g["wrong"] += w_; g["det"] += d; g["pred"] += p
        # độ trễ: từ khung hình thật của cú nảy tới khung đầu tiên app biết (provisional) / chắc chắn (confirmed)
        for e in bounces:
            cand = [g for g in gt_b if abs(g - e["frame_exact"]) <= 2]
            if cand:
                g0 = min(cand, key=lambda g: abs(g - e["frame_exact"]))
                errs.append(abs(g0 - e["frame_exact"]))
                lat.append(e["first_seen_f"] - g0)
                if e.get("confirmed_f") is not None:
                    conf_lat.append(e["confirmed_f"] - g0)
    print(f"{a.trials} rally mô phỏng, server bỏ {a.drop:.0%} frame, court_poly={'không' if a.no_court else 'có'}")
    print(f"{'':13}{'TP':>5}{'FP':>5}{'FN':>5}{'Prec':>7}{'Rec':>7}{'F1':>7}{'ball<6px':>10}{'điểm sai':>10}")
    for n, g in agg.items():
        p = g["tp"] / max(1, g["tp"] + g["fp"]); r = g["tp"] / max(1, g["tp"] + g["fn"])
        print(f"{n:13}{g['tp']:5}{g['fp']:5}{g['fn']:5}{p:7.2f}{r:7.2f}{2 * p * r / max(1e-9, p + r):7.2f}{g['hit'] / max(1, g['vis']):10.2f}{g['wrong']:10}")
    if lat:
        ms_per_frame = 1000 / FPS
        print(f"v2_live độ trễ dấu BOUNCE: sớm (provisional) trung vị {np.median(lat):.0f} frame = {np.median(lat) * ms_per_frame:.0f} ms; "
              f"chắc chắn (confirmed) trung vị {np.median(conf_lat):.0f} frame = {np.median(conf_lat) * ms_per_frame:.0f} ms, p90 {np.percentile(conf_lat, 90) * ms_per_frame:.0f} ms; "
              f"sai lệch thời điểm {np.mean(errs):.2f} frame")
    print(f"v2_live CPU/frame: trung vị {np.median(ms_all):.1f} ms, p95 {np.percentile(ms_all, 95):.1f} ms, max {max(ms_all):.1f} ms (chỉ phần tracking+sự kiện, không gồm YOLO)")


if __name__ == "__main__":
    main()
