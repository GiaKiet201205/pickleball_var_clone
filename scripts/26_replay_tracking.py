"""Compare experimental ball acquisition using saved YOLO candidates only.

This is an approximate replay, not a reproduction of analyze_camera:
scene spans are reused, but court hints and pipeline-only detections are
not available in the standalone candidate cache. No video or inference.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickvar.config import load_config
from pickvar.tracker import BallTracker, finalize_track
# Numeric script filenames cannot be imported using a normal import statement.
from importlib import import_module

evaluate = import_module("25_score_tracking").evaluate
ratio = import_module("25_score_tracking").ratio


class MotionAcquireTracker(BallTracker):
    """Experimental consecutive moving-tracklet confirmation on acquisition."""

    def __init__(self, confirm=2, acquire_conf=0., **kwargs):
        super().__init__(**kwargs)
        self.confirm = confirm
        self.acquire_conf = float(acquire_conf)
        self.history = []
        self.history_frame = None

    def _start_candidate(self, f, dets):
        dets = [d for d in dets if d[2] >= self.acquire_conf]
        if not dets:
            self.history = []
            self.history_frame = None
            return None
        if self.history_frame != f - 1:
            self.history = []
        self.history_frame = f
        scale = self.gate_px / max(1.0, self.base_gate_px)
        min_motion = 1.5 * scale
        max_motion = 2.0 * self.gate_px
        new = []
        for d in dets:
            best = (d,)
            best_score = -math.inf
            for path in self.history:
                prev = path[-1]
                dx, dy = d[0]-prev[0], d[1]-prev[1]
                speed = math.hypot(dx, dy)
                if not min_motion <= speed <= max_motion:
                    continue
                turn = 0.0
                if len(path) >= 2:
                    vx = prev[0]-path[-2][0]
                    vy = prev[1]-path[-2][1]
                    residual = math.hypot(dx-vx, dy-vy)
                    # Broad allowance for turns; this applies only at acquisition.
                    if residual > max(12.0*scale, 1.5*math.hypot(vx, vy)):
                        continue
                    turn = residual / max(12.0*scale, speed+math.hypot(vx, vy))
                trial = (path + (d,))[-self.confirm:]
                quality = sum(p[2] for p in trial)/len(trial) - .25*turn
                # Prefer longer evidence, then confidence and smoothness.
                if (len(trial), quality) > (len(best), best_score):
                    best, best_score = trial, quality
            new.append(best)
        self.history = new
        confirmed = [p for p in new if len(p) >= self.confirm]
        if not confirmed:
            return None
        def score(path):
            speed = math.hypot(path[-1][0]-path[-2][0], path[-1][1]-path[-2][1])
            return sum(p[2] for p in path)/len(path) + .1*min(1., speed/(15*scale))
        chosen = max(confirmed, key=score)
        result = self._start(f, chosen[-1])
        self.kf.s[2:] = [chosen[-1][0]-chosen[-2][0], chosen[-1][1]-chosen[-2][1]]
        self.history = []
        self.history_frame = None
        return result


def replay(report, profile, cfg, confirm, conf, acquire_conf=0.):
    meta = report["pipeline"][profile]["meta"]
    spans = meta.get("analysis_spans")
    if spans is None:
        start = int(meta.get("first_frame", 0))
        spans = [{"start": start, "end": start+int(meta["n_frames_processed"])-1}]
    candidates = {int(p["frame"]): p["candidates"] for p in report["per_frame"]}
    result = []
    for span in spans:
        tracker = (MotionAcquireTracker(confirm=confirm, acquire_conf=acquire_conf, **cfg)
                   if confirm else BallTracker(**cfg))
        tracker.set_frame_size(meta["width"], meta["height"])
        points = []
        for f in range(int(span["start"]), int(span["end"])+1):
            dets = [tuple(d) for d in candidates.get(f, []) if d[2] >= conf]
            obs = tracker.update(f, dets)
            if obs is not None:
                points.append(obs)
        result.extend(finalize_track(points, cfg["max_interp"], cfg["min_seg_len"]))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--labels", type=Path, default=Path("data/labels/side"))
    p.add_argument("--profile", default="unfiltered")
    p.add_argument("--margin", type=float, default=3.0)
    p.add_argument("--dual-conf", action="store_true", help="Compare separate acquisition and active tracking confidence floors")
    a = p.parse_args()
    cfg = load_config()["analyze"]["tracker"]
    print("Approximate cached replay: same candidates and scene spans per variant.")
    print("No court hints; baseline replay may differ from the original pipeline.")
    for path in a.reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        stem = re.sub(r"[^0-9A-Za-z_-]+", "-", Path(report["video"]).stem).strip("-") or "video"
        original = report["pipeline"][a.profile]
        print(f"\n===== {path} =====")
        print("variant                       correct  wrong  missing   P       R       F1")
        def show(name):
            c = evaluate(report, a.profile, a.labels, stem, a.margin)
            tp = c["track_correct"]
            fp = c["track_wrong_positive"] + c["track_false_negative_frame"]
            fn = c["positive"] - tp
            print(f"{name:29} {tp:7} {fp:6} {c['track_missing']:8}   "
                  f"{ratio(tp,tp+fp):7} {ratio(tp,tp+fn):7} {ratio(2*tp,2*tp+fp+fn)}")
        show("saved pipeline")
        if a.dual_conf:
            # Keep the current track's weaker measurements available. Require
            # higher-confidence observations only when acquiring a new track.
            variants = [(0, .05, .05), (0, .10, .10),
                        (2, .10, .10), (2, .05, .10), (2, .075, .10),
                        (2, .05, .15), (2, .075, .15), (3, .05, .10)]
        else:
            variants = [(0, .05, .05), (0, .10, .10), (0, .20, .20),
                        (2, .05, .05), (3, .05, .05), (2, .10, .10), (3, .10, .10)]
        for confirm, conf, acquire_conf in variants:
            ball = replay(report, a.profile, cfg, confirm, conf, acquire_conf)
            report["pipeline"][a.profile] = dict(original, ball=ball)
            name = (f"n{confirm}/start{acquire_conf:.3f}/keep{conf:.3f}"
                    if a.dual_conf else f"acq{confirm}/conf{conf:.2f}")
            show(name)
        report["pipeline"][a.profile] = original
    print("\nExperimental replay only. Validate the winning variant in the real pipeline.")


if __name__ == "__main__":
    main()
