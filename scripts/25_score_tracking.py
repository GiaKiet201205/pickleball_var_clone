"""Score cached ball diagnostics against manually reviewed, sparse YOLO labels.

No model inference, video decoding, or output video. This is a center-point
metric, not bounding-box mAP or a bounce/IN-OUT accuracy metric.
"""
import argparse
import json
import math
import re
from pathlib import Path


def evaluate(report, profile, labels, stem, margin):
    run = report["pipeline"][profile]
    meta = run["meta"]
    width, height = int(meta["width"]), int(meta["height"])
    if min(width, height) <= 0:
        raise ValueError("Invalid report dimensions")
    raw = {int(p["frame"]): p["candidates"] for p in report["per_frame"]}
    track = {int(p["f"]): p for p in run["ball"]}
    first = int(meta.get("first_frame", 0))
    end = first + int(meta["n_frames_processed"])
    pattern = re.compile(re.escape(stem) + r"_(\d{6})\.txt$")
    counts = dict(labeled=0, positive=0, negative=0, raw_hit=0,
                  raw_false_candidates=0, raw_candidates=0, raw_on_negative=0,
                  track_correct=0, track_wrong_positive=0, track_missing=0,
                  track_false_negative_frame=0, track_correct_det=0,
                  track_correct_interp=0, track_wrong_det=0, track_wrong_interp=0)
    for path in sorted(labels.glob("*.txt")):
        match = pattern.fullmatch(path.name)
        if not match:
            continue
        f = int(match[1])
        if not first <= f < end or f not in raw:
            continue
        boxes = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            cls, x, y, w, h = line.split()[:5]
            if cls != "0":
                raise ValueError(f"Unexpected class in {path}")
            x, y, w, h = map(float, (x, y, w, h))
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError(f"Invalid YOLO label in {path}")
            boxes.append((x*width, y*height, w*width/2, h*height/2))
        if len(boxes) > 1:
            raise ValueError(f"Expected one main ball in {path}")
        def matches(x, y):
            return any(abs(x-cx) <= hw+margin and abs(y-cy) <= hh+margin
                       for cx, cy, hw, hh in boxes)
        candidates = raw[f]
        hits = sum(matches(x, y) for x, y, _ in candidates)
        p = track.get(f)
        counts["labeled"] += 1
        counts["positive" if boxes else "negative"] += 1
        counts["raw_candidates"] += len(candidates)
        counts["raw_false_candidates"] += len(candidates)-hits
        counts["raw_hit"] += int(hits > 0)
        counts["raw_on_negative"] += int(not boxes and bool(candidates))
        if p is None:
            counts["track_missing"] += int(bool(boxes))
        elif matches(p["x"], p["y"]):
            counts["track_correct"] += 1
            key = "track_correct_" + p["state"]
            if key in counts:
                counts[key] += 1
        else:
            counts["track_wrong_positive" if boxes else "track_false_negative_frame"] += 1
            key = "track_wrong_" + p["state"]
            if key in counts:
                counts[key] += 1
    if not counts["labeled"]:
        raise ValueError(f"No matching reviewed labels for {stem} in {labels}")
    return counts


def ratio(num, den):
    return f"{num/den:.1%}" if den else "N/A"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--labels", type=Path, default=Path("data/labels/side"))
    p.add_argument("--profile", default="unfiltered")
    p.add_argument("--stem", help="Override sanitized source video stem")
    p.add_argument("--margin", type=float, default=3.0,
                   help="Extra pixel tolerance around manual box (default 3)")
    a = p.parse_args()
    if not math.isfinite(a.margin) or a.margin < 0:
        p.error("--margin must be finite and nonnegative")
    print(f"Center match: inside reviewed YOLO box + {a.margin:g}px margin")
    for path in a.reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        stem = a.stem or re.sub(r"[^0-9A-Za-z_-]+", "-", Path(report["video"]).stem).strip("-") or "video"
        c = evaluate(report, a.profile, a.labels, stem, a.margin)
        n_pred = c["track_correct"]+c["track_wrong_positive"]+c["track_false_negative_frame"]
        print(f"\n===== {path} | {a.profile} =====")
        print(f"Reviewed frames: {c['labeled']} | ball: {c['positive']} | no ball: {c['negative']}")
        print(f"Raw YOLO hit: {c['raw_hit']}/{c['positive']} ({ratio(c['raw_hit'],c['positive'])})")
        print(f"Raw wrong candidates: {c['raw_false_candidates']}/{c['raw_candidates']}")
        print(f"Raw frames with false candidates on negative labels: {c['raw_on_negative']}/{c['negative']}")
        print(f"Tracking correct: {c['track_correct']} (det={c['track_correct_det']}, interp={c['track_correct_interp']})")
        print(f"Tracking wrong position on positive frames: {c['track_wrong_positive']}")
        print(f"Tracking missing on positive frames: {c['track_missing']}")
        print(f"Tracking false on negative frames: {c['track_false_negative_frame']}")
        print(f"Tracking wrong points: det={c['track_wrong_det']}, interp={c['track_wrong_interp']}")
        print(f"Tracking point precision: {ratio(c['track_correct'],n_pred)}")
        print(f"Tracking point recall: {ratio(c['track_correct'],c['positive'])}")
    print("\nSparse labels only; results do not establish bounce or IN/OUT accuracy.")


if __name__ == "__main__":
    main()
