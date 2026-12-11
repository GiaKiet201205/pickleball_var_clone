"""Manual bounce labels and one-to-one evaluation in original, zero-based frames."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

FIELDS = ("video", "frame", "type", "x", "y")


def read_labels(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: required columns: {','.join(FIELDS)}")
        rows = list(reader)
    seen = set()
    for row in rows:
        if not row["video"] or row["type"] not in {"bounce", "hit", "none"}:
            raise ValueError(f"Invalid video/type: {row}")
        if row["type"] == "none":
            continue
        frame = int(row["frame"])
        if frame < 0 or (row["video"], frame) in seen:
            raise ValueError(f"Negative or duplicate frame: {row}")
        seen.add((row["video"], frame))
        row["frame"] = frame
        for key in ("x", "y"):
            if row[key] and not math.isfinite(float(row[key])):
                raise ValueError(f"Invalid coordinate: {row}")
    if not rows:
        raise ValueError("Label CSV is empty")
    return rows


def evaluate(labels, predictions, tolerance=2):
    """Maximize matches, then minimize frame error. Duplicate predictions are FPs.

    Labels must cover every frame of each listed clip. A `none` row explicitly
    registers a reviewed clip with no bounces. Unreviewed videos are rejected.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    videos = {row["video"] for row in labels}
    if not videos:
        raise ValueError("No reviewed videos")
    if any(row["video"] not in videos for row in predictions):
        raise ValueError("Prediction video is absent from reviewed labels")
    report = dict(tp=0, fp=0, fn=0, tolerance_frames=tolerance, per_video={})
    errors = []
    for video in sorted(videos):
        truth = sorted(float(row["frame"]) for row in labels
                       if row["video"] == video and row["type"] == "bounce")
        predicted = sorted(float(row["frame"]) for row in predictions if row["video"] == video)
        if not all(math.isfinite(f) and f >= 0 for f in truth+predicted):
            raise ValueError("Frames must be finite and nonnegative")
        matches = []
        if truth and predicted:
            distances = np.abs(np.subtract.outer(truth, predicted))
            # One private dummy per truth permits any number of misses.
            penalty = (len(truth)+1)*(tolerance+1)
            cost = np.full((len(truth), len(predicted)+len(truth)), penalty)
            cost[:, :len(predicted)] = np.where(distances <= tolerance, distances, 2*penalty)
            rows, cols = linear_sum_assignment(cost)
            matches = [(int(r), int(c)) for r, c in zip(rows, cols)
                       if c < len(predicted) and distances[r, c] <= tolerance]
        matched_truth, matched_pred = {r for r, _ in matches}, {c for _, c in matches}
        detail = dict(tp=len(matches), fp=len(predicted)-len(matches), fn=len(truth)-len(matches),
                      matches=[dict(label_frame=truth[r], predicted_frame=predicted[c],
                                    error_frames=predicted[c]-truth[r]) for r, c in matches],
                      missed_frames=[f for i, f in enumerate(truth) if i not in matched_truth],
                      false_positive_frames=[f for i, f in enumerate(predicted) if i not in matched_pred])
        report["per_video"][video] = detail
        for key in ("tp", "fp", "fn"):
            report[key] += detail[key]
        errors.extend(abs(predicted[c]-truth[r]) for r, c in matches)
    tp, fp, fn = (report[k] for k in ("tp", "fp", "fn"))
    report.update(precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0.,
                  f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                  mean_absolute_error_frames=float(np.mean(errors)) if errors else None)
    return report


def label_video(video, output):
    """Frame-by-frame OpenCV annotator; writes only explicit manual labels."""
    import cv2
    from .label_frames import SequentialLabelFrames

    output = Path(output)
    rows = read_labels(output) if output.exists() else []
    video = str(video)
    existing = {int(r["frame"]): r for r in rows if r["video"] == video and r["type"] != "none"}
    cap = cv2.VideoCapture(video)
    reader = SequentialLabelFrames(video)
    frame, click = 0, [None, None]
    dirty, loaded_frame, source = True, None, None
    window = "Bounce labels: a/d step, j/l 10 frames, b bounce, h hit, x delete, q save"
    def on_mouse(event, x, y, flags, param):
        nonlocal dirty
        if event == cv2.EVENT_LBUTTONDOWN:
            click[:] = [x, y]
            dirty = True
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, on_mouse)
        while True:
            if loaded_frame != frame:
                source = reader.read(frame)
                loaded_frame = frame
            if dirty:
                image = source.copy()
                label = existing.get(frame)
                status = label["type"] if label else "unlabeled"
                text = f"frame {frame} | {status} | labels: {len(existing)} | q: save CSV"
                if label and label.get("x") not in (None, "") and label.get("y") not in (None, ""):
                    point = (round(float(label["x"])), round(float(label["y"])))
                    color = (0, 255, 0) if label["type"] == "bounce" else (255, 180, 0)
                    cv2.circle(image, point, 12, color, 2, cv2.LINE_AA)
                    cv2.drawMarker(image, point, color, cv2.MARKER_CROSS, 18, 2)
                    cv2.putText(image, label["type"].upper(), (point[0]+16, max(18, point[1]-12)),
                                cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
                if click[0] is not None:
                    point = tuple(click)
                    cv2.drawMarker(image, point, (0, 255, 255), cv2.MARKER_CROSS, 24, 1)
                    cv2.putText(image, "SELECTED - b: bounce / h: hit",
                                (12, 54), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
                cv2.putText(image, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
                cv2.imshow(window, image)
                dirty = False
            # Poll so a mouse click redraws immediately without a keyboard event.
            key = cv2.waitKey(20) & 0xff
            if key == ord("q"):
                break
            if key in (ord("b"), ord("h")):
                existing[frame] = dict(video=video, frame=frame, type="bounce" if key == ord("b") else "hit",
                                       x=click[0] if click[0] is not None else "",
                                       y=click[1] if click[1] is not None else "")
                click[:] = [None, None]
                dirty = True
            elif key == ord("x"):
                existing.pop(frame, None)
                click[:] = [None, None]
                dirty = True
            elif key in (ord("a"), ord("d"), ord("j"), ord("l")):
                delta = {ord("a"): -1, ord("d"): 1, ord("j"): -10, ord("l"): 10}[key]
                frame = min(max(0, frame+delta), max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))-1))
                click[:] = [None, None]
                dirty = True
    finally:
        cap.release()
        reader.release()
        cv2.destroyAllWindows()
    # Explicit q saves the reviewed clip. Existing labels for other videos survive.
    saved = [r for r in rows if r["video"] != video]+[existing[f] for f in sorted(existing)]
    if not existing:
        saved.append(dict(video=video, frame="", type="none", x="", y=""))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    label = commands.add_parser("label")
    label.add_argument("--video", required=True)
    label.add_argument("--labels", required=True)
    recover = commands.add_parser("recover-seek-labels", help="Recover labels from the old random-seek annotator")
    recover.add_argument("--labels", required=True)
    recover.add_argument("--output", required=True)
    recover.add_argument("--report", required=True)
    score = commands.add_parser("evaluate")
    score.add_argument("--labels", required=True)
    score.add_argument("--results", nargs="+", required=True, help="video_bounce result.json files")
    score.add_argument("--tolerance", type=float, default=2)
    score.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "label":
        label_video(args.video, args.labels)
        return
    if args.command == "recover-seek-labels":
        from .label_frames import recover_seek_labels
        report = recover_seek_labels(args.labels, args.output, args.report)
        print(f"Recovered {len(report['mappings'])} labels; changed {report['changed_labels']} frames")
        return
    labels = read_labels(args.labels)
    predictions, seen = [], set()
    for path in args.results:
        result = json.loads(Path(path).read_text(encoding="utf-8"))
        video = result["video"]
        if video in seen:
            raise ValueError(f"Duplicate result video: {video}")
        seen.add(video)
        predictions.extend(dict(video=video, frame=e.get("frame_exact", e["frame"])) for e in result["contacts"])
    if seen != {row["video"] for row in labels}:
        raise ValueError("Supply exactly one result for every reviewed video, including zero-contact results")
    report = evaluate(labels, predictions, args.tolerance)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"TP={report['tp']} FP={report['fp']} FN={report['fn']} F1={report['f1']:.3f}")


if __name__ == "__main__":
    main()
