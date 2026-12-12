"""Manual bounce labels and one-to-one evaluation in original, zero-based frames."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REQUIRED_FIELDS = ("video", "frame", "type", "x", "y")
FIELDS = REQUIRED_FIELDS + ("call",)


def read_labels(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not set(REQUIRED_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: required columns: {','.join(REQUIRED_FIELDS)}")
        rows = list(reader)
    seen = set()
    for row in rows:
        row["call"] = (row.get("call") or "").strip().upper()
        if row["call"] not in {"", "IN", "OUT"} or (row["call"] and row["type"] not in {"bounce", "bounce_occluded"}):
            raise ValueError(f"Invalid line call: {row}")
        if not row["video"] or row["type"] not in {"bounce", "bounce_occluded", "hit", "none"}:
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
    ignored = sum(row.get("type") == "trajectory_exit" for row in predictions)
    predictions = [row for row in predictions if row.get("type", "bounce") in {"bounce", "bounce_occluded"}]
    calls = dict(labeled=0, correct=0, wrong=0, abstained=0, missed=0, confusion={})
    visibility = {kind: dict(labeled=0, matched=0) for kind in ("bounce", "bounce_occluded")}
    report = dict(tp=0, fp=0, fn=0, tolerance_frames=tolerance, per_video={})
    errors = []
    prediction_kinds = {}
    for video in sorted(videos):
        truth_rows = sorted((row for row in labels if row["video"] == video and
                             row["type"] in {"bounce", "bounce_occluded"}), key=lambda row: float(row["frame"]))
        predicted_rows = sorted((row for row in predictions if row["video"] == video), key=lambda row: float(row["frame"]))
        truth = [float(row["frame"]) for row in truth_rows]
        predicted = [float(row["frame"]) for row in predicted_rows]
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
        for c, row in enumerate(predicted_rows):
            kind = row.get("result_kind", "legacy_contact")
            bucket = prediction_kinds.setdefault(kind, dict(predicted=0, matched=0, false_positive=0))
            bucket["predicted"] += 1
            bucket["matched" if c in matched_pred else "false_positive"] += 1
        matched = dict(matches)
        for r, row in enumerate(truth_rows):
            visibility[row["type"]]["labeled"] += 1
            visibility[row["type"]]["matched"] += int(r in matched)
            expected = (row.get("call") or "").upper()
            if not expected: continue
            calls["labeled"] += 1
            if r not in matched:
                calls["missed"] += 1
                continue
            prediction = predicted_rows[matched[r]]
            actual = (prediction.get("call") or prediction.get("verdict") or "").upper()
            if actual not in {"IN", "OUT"}:
                calls["abstained"] += 1
                continue
            calls["correct" if actual == expected else "wrong"] += 1
            key = expected + "->" + actual
            calls["confusion"][key] = calls["confusion"].get(key, 0) + 1
        report["per_video"][video] = detail
        for key in ("tp", "fp", "fn"):
            report[key] += detail[key]
        errors.extend(abs(predicted[c]-truth[r]) for r, c in matches)
    tp, fp, fn = (report[k] for k in ("tp", "fp", "fn"))
    report.update(precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0.,
                  f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                  mean_absolute_error_frames=float(np.mean(errors)) if errors else None)
    calls["accuracy_when_called"] = calls["correct"]/(calls["correct"]+calls["wrong"]) if calls["correct"]+calls["wrong"] else None
    calls["end_to_end_recall"] = calls["correct"]/calls["labeled"] if calls["labeled"] else None
    for row in visibility.values():
        row["recall"] = row["matched"]/row["labeled"] if row["labeled"] else None
    report.update(line_calls=calls, by_visibility=visibility, ignored_trajectory_exits=ignored, by_prediction_kind=prediction_kinds)
    return report


def result_predictions(result, *, include_review=False):
    """Prefer published geometry calls over internal proposals; never count LAST SEEN.

    Review markers are an opt-in hypothesis evaluation and remain identifiable.
    Manual labels are never consulted when extracting predictions.
    """
    video = result.get("video") or result["meta"]["video"]
    events = result.get("landing_estimates", result.get("contacts", result.get("events", [])))
    if include_review:
        from .occluded_bounce import public_occluded_markers
        markers = result.get("occluded_markers")
        if markers is None:
            markers = public_occluded_markers(result.get("bounce_v81", {}), events)
        events = list(events) + markers
    predictions = []
    for e in events:
        if e.get("type", "bounce") not in {"bounce", "bounce_occluded"}: continue
        if not include_review and (e.get("verdict") == "REVIEW" or e.get("marker_only")): continue
        predictions.append(dict(video=video, frame=e.get("frame_exact", e.get("frame")),
            type=e.get("type", "bounce"), verdict=e.get("verdict", ""), call=e.get("call", ""),
            result_kind=e.get("result_kind", "legacy_contact")))
    return video, predictions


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
    window = "Bounce labels: a/d step, j/l 10 frames, b bounce, o occluded, h hit, i IN/u OUT/c clear, x delete, q save"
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
                status = (label["type"] + " " + label.get("call", "")) if label else "unlabeled"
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
                    cv2.putText(image, "SELECTED - b: bounce / o: occluded / h: hit",
                                (12, 54), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
                cv2.putText(image, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
                cv2.imshow(window, image)
                dirty = False
            # Poll so a mouse click redraws immediately without a keyboard event.
            key = cv2.waitKey(20) & 0xff
            if key == ord("q"):
                break
            if key in (ord("b"), ord("o"), ord("h")):
                existing[frame] = dict(video=video, frame=frame, type={ord("b"): "bounce", ord("o"): "bounce_occluded", ord("h"): "hit"}[key], call="",
                                       x=click[0] if click[0] is not None else "",
                                       y=click[1] if click[1] is not None else "")
                click[:] = [None, None]
                dirty = True
            elif key in (ord("i"), ord("u"), ord("c")):
                label = existing.get(frame)
                if label and label["type"] in {"bounce", "bounce_occluded"}:
                    label["call"] = {ord("i"): "IN", ord("u"): "OUT", ord("c"): ""}[key]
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
    score.add_argument("--results", nargs="+", required=True, help="Offline or pipeline result.json files")
    score.add_argument("--include-review", action="store_true", help="Score occluded hypotheses too; not confirmed bounces")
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
        video, extracted = result_predictions(result, include_review=args.include_review)
        if video in seen:
            raise ValueError(f"Duplicate result video: {video}")
        seen.add(video)
        predictions.extend(extracted)
    if seen != {row["video"] for row in labels}:
        raise ValueError("Supply exactly one result for every reviewed video, including zero-contact results")
    report = evaluate(labels, predictions, args.tolerance)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"TP={report['tp']} FP={report['fp']} FN={report['fn']} F1={report['f1']:.3f}")


if __name__ == "__main__":
    main()
