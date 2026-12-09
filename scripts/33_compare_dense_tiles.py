"""Test denser 3x3 YOLO tiling on reviewed frames of the original video.

Compare cached baseline proposals, dense tiles alone and their union.
The grid is independent of labels and covers the entire image, including OUT
areas. Only sampled frames are inferred; no training or video export.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
from pickvar.config import load_config,resolve
from pickvar.detectors import BallDetector
from importlib import import_module

labels_for=import_module("28_compare_detectors").labels_for


def dense_candidates(detector,frame,imgsz,overlap=.20):
    h,w=frame.shape[:2]
    tw=min(w,max(32,math.ceil(w/(3-2*overlap))))
    th=min(h,max(32,math.ceil(h/(3-2*overlap))))
    xs=sorted({round((w-tw)*i/2) for i in range(3)})
    ys=sorted({round((h-th)*i/2) for i in range(3)})
    candidates=[]
    for y in ys:
        for x in xs:
            candidates.extend((float(px+x),float(py+y),float(c))
                              for px,py,c in detector._predict(frame[y:y+th,x:x+tw],imgsz))
    return detector._deduplicate(candidates)


def score(raw,boxes,threshold):
    pos=neg=hits=total=wrong=neg_fp=top_hit=0
    for f,labels in boxes.items():
        points=[p for p in raw[f] if p[2]>=threshold]
        def match(p):
            return any(abs(p[0]-x)<=hw+3 and abs(p[1]-y)<=hh+3 for x,y,hw,hh in labels)
        hit=int(any(match(p) for p in points))
        pos+=bool(labels);neg+=not labels;hits+=hit;total+=len(points)
        wrong+=len(points)-hit
        neg_fp+=bool(points) and not labels
        top_hit+=bool(points) and match(max(points,key=lambda p:p[2]))
    return pos,neg,hits,total,wrong,neg_fp,top_hit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--review",type=Path,required=True)
    p.add_argument("--labels",type=Path,default=Path("data/labels/side"))
    p.add_argument("--tile-imgsz",type=int,default=960)
    p.add_argument("--device",default="0")
    p.add_argument("--output",type=Path,help="Optional JSON cache of sampled proposals only")
    a=p.parse_args()
    if a.tile_imgsz<32:p.error("--tile-imgsz must be at least 32")
    report=json.loads(a.report.read_text())
    review=json.loads(a.review.read_text())
    if not review.get("review_complete"):raise SystemExit("Manual review not complete")
    video=Path(report["video"]).expanduser().resolve()
    if video!=Path(review["video"]).expanduser().resolve() or video.stat().st_size!=review["video_bytes"]:
        raise SystemExit("Source video differs from review")
    meta=report["pipeline"]["unfiltered"]["meta"]
    w,h=int(meta["width"]),int(meta["height"])
    if (w,h)!=(review["width"],review["height"]):raise SystemExit("Dimensions differ")
    raw={int(p["frame"]):p["candidates"] for p in report["per_frame"]}
    stem=re.sub(r"[^0-9A-Za-z_-]+","-",video.stem).strip("-") or "video"
    pattern=re.compile(re.escape(stem)+r"_(\d{6})\.txt$")
    boxes={}
    for path in sorted(a.labels.glob("*.txt")):
        match=pattern.fullmatch(path.name)
        if match and int(match[1]) in raw:
            boxes[int(match[1])]=labels_for(path,w,h)
    if not boxes:raise SystemExit("No matching sparse ball labels")
    marks=[e for e in review["events"] if e["kind"]=="bounce"]
    wanted=set(boxes)
    for e in marks:wanted.update(f for f in range(e["frame"]-5,e["frame"]+6) if f in raw)
    if not wanted:raise SystemExit("No frames to evaluate")
    cfg=load_config()["analyze"]
    detector=BallDetector(resolve(report["model"]),cfg["ball_imgsz"],cfg["ball_conf"],a.device)
    print(f"Cached model: {report['model']} | {len(boxes)} sparse labels | {len(wanted)} sampled video frames",flush=True)
    print(f"3x3 whole-image crops, overlap=.20, tile imgsz={a.tile_imgsz}, detector floor={detector.conf}",flush=True)
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit("Cannot open video")
    dense={};union={}
    try:
        for f in range(max(wanted)+1):
            ok,frame=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode frame {f}")
            if f not in wanted:continue
            if frame.shape[:2]!=(h,w):raise RuntimeError("Frame dimensions changed")
            dense[f]=dense_candidates(detector,frame,a.tile_imgsz)
            union[f]=detector._deduplicate(list(raw[f])+dense[f])
            if len(dense)%25==0 or len(dense)==len(wanted):
                print(f"Processed {len(dense)}/{len(wanted)} sampled frames",flush=True)
    finally:
        cap.release()
    variants={"cached baseline":raw,"dense3x3":dense,"baseline+dense":union}
    print("\nSparse ball-center labels (+3px margin)")
    print("variant            conf    hit/pos   wrong/total   negFP/neg   top1/pos")
    for name,points in variants.items():
        for t in (.05,.10,.15,.20):
            pos,neg,hit,total,wrong,neg_fp,top=score(points,boxes,t)
            print(f"{name:18} {t:.2f}   {hit:3}/{pos:<3}    {wrong:4}/{total:<4}    {neg_fp:3}/{neg:<3}    {top:3}/{pos}")
    print("\nExact contact frame: nearest candidate distance to floor click (px), confidence")
    for e in marks:
        f=e["frame"];xy=e.get("image_xy")
        print(f"Frame {f}:",end=" ")
        for name,points in variants.items():
            nearest=min(points.get(f,[]),key=lambda q:math.dist(q[:2],xy),default=None) if xy is not None else None
            value=f"{math.dist(nearest[:2],xy):.1f}px@{nearest[2]:.3f}" if nearest is not None else "-"
            print(f"{name}={value}",end=" | ")
        print()
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(dict(video=str(video),model=report["model"],sampled_only=True,
            tile_imgsz=a.tile_imgsz,per_frame=[dict(frame=f,baseline=raw[f],dense=dense[f],union=union[f])
                                               for f in sorted(wanted)]),indent=2))
        print("Saved sampled cache:",a.output)
    print("Contact proximity is not proof of ball identity or a bounce. Validation is a tuning set.")
    print("No training, full-video inference, MP4 export, or production changes.")


if __name__=="__main__":main()
