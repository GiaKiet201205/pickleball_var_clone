"""Select a small review queue from a NEW training video; never auto-label negatives.

Samples at most --scan frames, saves at most --max-frames JPEGs, and writes
no MP4. Multiple candidates are a proxy for difficult images, not proof
of false positives. Review every selected frame before dataset preparation.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from pickvar.config import load_config, path_of, resolve
from pickvar.detectors import BallDetector
from pickvar.video_io import sanitize


def spaced(items, count):
    if count >= len(items):
        return list(items)
    if count <= 0:
        return []
    return [items[min(len(items)-1, int((i+.5)*len(items)/count))]
            for i in range(count)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--cam", choices=["side", "top"], default="side")
    p.add_argument("--model", default="models/ball_candidate.pt")
    p.add_argument("--device", default="0")
    p.add_argument("--scan", type=int, default=600)
    p.add_argument("--max-frames", type=int, default=200)
    p.add_argument("--tiles", action="store_true")
    a = p.parse_args()
    if not 1 <= a.max_frames <= a.scan:
        p.error("Require 1 <= --max-frames <= --scan")
    video = a.video.expanduser().resolve()
    if not video.is_file():
        p.error("Video source does not exist")
    cfg = load_config()
    stem = sanitize(video.stem)
    if stem.lower() in {"test", "validation"}:
        p.error("Use a new training source, not test.mp4 or validation.mp4")
    # Prevent accidental reuse of an already labeled video stem.
    for key in ("frames", "labels", "prelabels"):
        for cam in cfg["cameras"]:
            if any((path_of(cfg, key)/cam).glob(f"{stem}_*")):
                p.error(f"Source stem already exists under {key}/{cam}: {stem}")
    for heldout in (video.parent/"validation.mp4", video.parent/"test.mp4"):
        if heldout.is_file() and video.samefile(heldout):
            p.error("Use a different source video")
    model = resolve(a.model)
    ac = cfg["analyze"]
    detector = BallDetector(model, ac["ball_imgsz"], ac["ball_conf"], a.device)
    detector.configure_ball_search(dict(ac, ball_tiles=a.tiles))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Cannot open source video")
    groups = {"multi": [], "single": [], "none": []}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise SystemExit("Cannot determine total frame count")
    stride = max(1, math.ceil(total/a.scan))
    scanned = 0
    try:
        f = 0
        while cap.grab():
            if f % stride == 0:
                ok, frame = cap.retrieve()
                if ok:
                    n = len(detector.model_candidates(frame))
                    group = "multi" if n >= 2 else "single" if n == 1 else "none"
                    groups[group].append(f)
                    scanned += 1
                    if scanned % 50 == 0:
                        print(f"Scanned {scanned}/{math.ceil(total/stride)}", flush=True)
                if scanned >= a.scan:
                    break
            f += 1
    finally:
        cap.release()
    # 50% ambiguous frames; retain broad coverage of single and zero proposals.
    quota = {"multi": a.max_frames//2, "single": a.max_frames//4}
    quota["none"] = a.max_frames-sum(quota.values())
    selected = set()
    for k, items in groups.items():
        selected.update(spaced(items, quota[k]))
    remaining = sorted(f for items in groups.values() for f in items if f not in selected)
    selected.update(spaced(remaining, a.max_frames-len(selected)))
    if not selected:
        raise SystemExit("No frames selected")
    out = path_of(cfg, "frames")/a.cam
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Cannot reopen source video")
    saved = 0
    try:
        f = 0
        stop = max(selected)
        while f <= stop and cap.grab():
            if f in selected:
                ok, frame = cap.retrieve()
                dest = out/f"{stem}_{f:06d}.jpg"
                if not ok or dest.exists() or not cv2.imwrite(str(dest), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                    raise SystemExit(f"Could not save {dest}; partial queue retained")
                saved += 1
            f += 1
    finally:
        cap.release()
    print("Scanned candidates:", {k: len(v) for k,v in groups.items()})
    print("Selected:", {k: sum(f in selected for f in v) for k,v in groups.items()})
    print(f"Saved {saved}/{len(selected)} JPEGs to {out}; no labels or MP4 created.")
    if saved != len(selected):
        raise SystemExit("Incomplete extraction")
    imgs = sorted(out.glob("*.jpg"))
    start = next(i for i, img in enumerate(imgs) if img.name.startswith(stem+"_"))
    print(f"Review queue starts at index {start}")
    print("Do not use a clip from a validation match for training.")


if __name__ == "__main__":
    main()
