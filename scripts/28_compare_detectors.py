"""Compare raw VAR ball candidates on reviewed images, without video exports.

Center match = candidate inside YOLO label box plus pixel margin.
One correct candidate per positive image; duplicates count as extra proposals.
This is not bounding-box mAP, tracking accuracy, or independent test accuracy.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from pickvar.config import load_config, resolve
from pickvar.detectors import BallDetector


def labels_for(path, width, height):
    boxes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = line.split()
        x, y, w, h = map(float, (x,y,w,h))
        if cls != "0" or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"Invalid ball label: {path}")
        boxes.append((x*width,y*height,w*width/2,h*height/2))
    if len(boxes) > 1:
        raise ValueError(f"Expected at most one main ball: {path}")
    return boxes


def score(detector, pairs, margin, thresholds):
    counts = {t: dict(pos=0, neg=0, hits=0, candidates=0, wrong=0, neg_fp=0, top_hit=0) for t in thresholds}
    for i,(img,lab) in enumerate(pairs,1):
        frame = cv2.imread(str(img))
        if frame is None:
            raise ValueError(f"Cannot read {img}")
        h,w = frame.shape[:2]
        boxes = labels_for(lab,w,h)
        points = detector.model_candidates(frame)
        def match(p):
            return any(abs(p[0]-x)<=hw+margin and abs(p[1]-y)<=hh+margin
                       for x,y,hw,hh in boxes)
        for t,c in counts.items():
            candidates = [p for p in points if p[2]>=t]
            hit = int(any(match(p) for p in candidates))
            c["pos"] += int(bool(boxes))
            c["neg"] += int(not boxes)
            c["hits"] += hit
            c["candidates"] += len(candidates)
            c["wrong"] += len(candidates)-hit
            c["neg_fp"] += int(not boxes and bool(candidates))
            c["top_hit"] += int(bool(candidates) and match(max(candidates,key=lambda p:p[2])))
        if i % 50 == 0 or i == len(pairs):
            print(f"Processed {i}/{len(pairs)} images",flush=True)
    return counts


def pct(a,b):
    return f"{a/b:.1%}" if b else "N/A"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=["models/ball_candidate.pt","models/ball_candidate_v2.pt"])
    p.add_argument("--dataset", type=Path, default=Path("data/dataset/ball_all_video"))
    p.add_argument("--device", default="0")
    p.add_argument("--margin", type=float, default=3.)
    p.add_argument("--include-hard-train", action="store_true",
                   help="Also report training source hard_train separately (not held-out)")
    a=p.parse_args()
    if not math.isfinite(a.margin) or a.margin<0:
        p.error("Margin must be finite and nonnegative")
    cfg=load_config()["analyze"]
    groups={}
    for split,pattern in [("val","*.jpg")]+([("train","side__hard_train_*.jpg")] if a.include_hard_train else []):
        pairs=[(img,a.dataset/"labels"/split/(img.stem+".txt")) for img in sorted((a.dataset/"images"/split).glob(pattern))]
        if not pairs or any(not lab.is_file() for _,lab in pairs):
            p.error(f"Missing images or labels in {split}")
        groups[split]=pairs
    thresholds=sorted(set([float(cfg["ball_conf"])]+[t for t in (.10,.15,.20) if t>=cfg["ball_conf"]]))
    print(f"Full image={cfg['ball_imgsz']} tile={cfg.get('ball_tile_imgsz',960)} detector floor={cfg['ball_conf']} tiles=True margin={a.margin}px")
    print("Threshold rows filter the same merged proposals, not independent detector reruns.")
    for model in a.models:
        detector=BallDetector(resolve(model),cfg["ball_imgsz"],cfg["ball_conf"],a.device)
        detector.configure_ball_search(dict(cfg,ball_tiles=True))
        for split,pairs in groups.items():
            print(f"\n===== {model} | {split} ({len(pairs)} images) =====",flush=True)
            counts=score(detector,pairs,a.margin,thresholds)
            print("conf    hit/positive   recall    wrong/total    proposal P    neg FP/neg    top1 hit/positive")
            for t,c in counts.items():
                print(f"{t:5.2f}   {c['hits']:3}/{c['pos']:<3}       {pct(c['hits'],c['pos']):7}   "
                      f"{c['wrong']:4}/{c['candidates']:<4}      {pct(c['hits'],c['candidates']):7}       "
                      f"{c['neg_fp']:3}/{c['neg']:<3}        {c['top_hit']:3}/{c['pos']}")
    print("\nValidation is a tuning set. hard_train, if included, is training data.")
    print("JPEG images only; no training, video output or files saved.")


if __name__=="__main__":
    main()
