"""Replay cached real detector candidates; labels enter scoring only.

Compare both tracking/event cores on identical detections, alongside a saved
full-pipeline reference. No model inference, training or threshold search.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pickvar.ball_track_v2 import Config, run_pipeline
from pickvar.bounce_evaluation import evaluate, read_labels, result_predictions
from pickvar.config import load_config
from pickvar.events import compute_events
from pickvar.tracker import BallTracker, finalize_track


def benchmark(raw, reference, labels, cfg):
    video = reference.get("video") or reference["meta"]["video"]
    if {r["video"] for r in labels} != {video}:
        raise ValueError("Labels must cover exactly the reference video")
    fps = reference.get("fps") or reference["meta"]["fps"]
    width, height = reference.get("image_size") or [reference["meta"]["width"], reference["meta"]["height"]]
    frames = sorted((int(f), d) for f, d in raw.items())
    if not frames:
        raise ValueError("Empty candidate cache")
    expected = reference.get("frames", reference.get("meta", {}).get("n_frames_processed"))
    if expected != len(frames) or frames[0][0] != 0 or frames[-1][0] != expected - 1:
        raise ValueError("Use a complete cache and a full-clip reference; partial clips bias recall")
    spans, dets, times = [], {}, {}
    for f, row in frames:
        scene = row["scene"]
        if spans and spans[-1]["scene_id"] == scene and spans[-1]["end"] == f - 1:
            spans[-1]["end"] = f
        else:
            spans.append(dict(start=f, end=f, scene_id=scene))
        dets[f] = [(p["x"], p["y"], p["conf"]) for p in row["candidates"]]
        times[f] = row["t"]
    courts = {int(f): d["corners"] for f, d in reference.get("court_projections", {}).items()
              if d and d.get("coverage") == "full"}
    # contact_people is sampled around prior candidates and biases comparison;
    # only a complete per-frame player stream may enter either core.
    players = {int(f): d for f, d in reference.get("players", {}).items()}
    legacy, legacy_events = [], []
    for span in spans:
        tracker = BallTracker(**cfg["analyze"]["tracker"])
        tracker.set_frame_size(width, height)
        measured = []
        for f in range(span["start"], span["end"] + 1):
            point = tracker.update(f, dets[f])
            if point:
                measured.append(dict(point, t=times[f]))
        tc = cfg["analyze"]["tracker"]
        path = finalize_track(measured, tc["max_interp"], tc["min_seg_len"])
        legacy.extend(path)
        legacy_events.extend(compute_events(path, players, None, fps, "side", cfg))
    vc = Config(fps=fps, width=width, **cfg["analyze"].get("ball_track_v2", {}))
    path, events, display = run_pipeline(dets, vc, spans, players, courts, times)
    score = lambda evs: evaluate(labels, [dict(video=video, frame=e["frame_exact"], type=e["type"])
                                        for e in evs if e["type"] == "bounce"])
    _, published = result_predictions(reference)
    report = dict(video=video, frames=len(frames), candidates_present_frames=sum(bool(v) for v in dets.values()),
        candidates_present_fraction=sum(bool(v) for v in dets.values()) / len(frames),
        note="Candidate presence is not true-ball recall. Single-clip descriptive comparison, not held-out accuracy. "
             "Legacy/v2 cores share cached detections; the full reference may use extra image evidence. "
             "Partial contact-context poses are excluded from both cores.",
        pose_available=bool(players), config=vars(vc),
        legacy_core=score(legacy_events), v2_core=score(events), saved_full_reference=evaluate(labels, published),
        measured_frames=dict(legacy=len(legacy), v2=len(path)))
    result = dict(meta=dict(video=video, fps=fps, width=width, height=height,
                           n_frames_processed=len(frames), analysis_spans=spans,
                           ball_tracking_backend="v2", candidate_cache_replay=True),
                  ball=path, events=events, display_ball=display, players=players)
    return report, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-candidates", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--labels", default="data/bounce_labels_recovered.csv")
    parser.add_argument("--config")
    parser.add_argument("--output", default="outputs/ball_v2_benchmark")
    args = parser.parse_args()
    report, result = benchmark(json.loads(Path(args.raw_candidates).read_text()),
        json.loads(Path(args.reference).read_text()), read_labels(args.labels), load_config(args.config))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in [("report.json", report), ("result.json", result)]:
        (output / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    print(f"Candidate presence: {report['candidates_present_frames']}/{report['frames']} "
          f"({report['candidates_present_fraction']:.1%}); not detector recall")
    for name in ("legacy_core", "v2_core", "saved_full_reference"):
        r = report[name]
        print(f"{name}: TP={r['tp']} FP={r['fp']} FN={r['fn']} F1={r['f1']:.3f}")


if __name__ == "__main__":
    main()
