"""Audit pose proximity at cached bounce proposals, including known positives.

Run the existing pose weights only on selected source frames, not ball YOLO.
Report geometry as evidence, not a ground-contact classification.
"""
import argparse
import json
import math
from pathlib import Path
from importlib import import_module
import cv2
import numpy as np

low=import_module("38_compare_low_bounces")
sparse=low.sparse
short=low.short


def distance_to_segment(p,a,b):
    d=b-a
    t=float(np.dot(p-a,d)/max(np.dot(d,d),1e-9))
    return float(np.linalg.norm(p-a-np.clip(t,0,1)*d))


def pose_evidence(point,box,kpts,conf):
    p=np.asarray(point,float)
    x1,y1,x2,y2=map(float,box)
    h=max(1.,y2-y1)
    valid=lambda i: conf[i]>=.35 and np.isfinite(kpts[i]).all() and np.any(kpts[i])
    wrists=[float(np.linalg.norm(p-kpts[i]))/h for i in (9,10) if valid(i)]
    ankles=[float(np.linalg.norm(p-kpts[i]))/h for i in (15,16) if valid(i)]
    arms=[]
    for elbow,wrist in ((7,9),(8,10)):
        if valid(elbow) and valid(wrist):
            a,b=kpts[elbow],kpts[wrist]
            # Extended forearm is only a proxy for possible paddle reach.
            if np.linalg.norm(b-a)>=.03*h:
                arms.append(distance_to_segment(p,a,b+.75*(b-a))/h)
    return dict(height=round(h,1),
                box=[round(float(v),1) for v in box],
                wrist=min(wrists,default=None),arm=min(arms,default=None),
                ankle=min(ankles,default=None),
                foot_clearance=(y2-p[1])/h,
                box_distance=math.hypot(max(x1-p[0],0,p[0]-x2),max(y1-p[1],0,p[1]-y2))/h)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--reviews",required=True,nargs="+",type=Path)
    p.add_argument("--model",default="yolo11s-pose.pt",type=Path)
    p.add_argument("--device",default=None)
    a=p.parse_args()
    if not a.model.is_file():raise SystemExit(f"Existing local pose weights not found: {a.model}; pass --model PATH (no automatic download)")
    report=json.loads(a.report.read_text())
    video=Path(report["video"]).expanduser().resolve()
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    w,h=int(meta["width"]),int(meta["height"]);scale=max(w,h)/1280.
    raw={int(p["frame"]):p["candidates"] for p in report["per_frame"]}
    track={int(p["f"]):p for p in run["ball"]}
    jobs=[]
    for path in a.reviews:
        r=json.loads(path.read_text())
        if not r.get("review_complete"):raise SystemExit(f"Incomplete review {path}")
        if Path(r["video"]).expanduser().resolve()!=video or r["video_bytes"]!=video.stat().st_size or (r["width"],r["height"])!=(w,h):
            raise SystemExit(f"Source mismatch: {path}")
        lo,hi=r["review_start"],r["review_end"]
        spans=meta.get("analysis_spans") or [dict(start=lo,end=hi)]
        spans=[dict(start=max(lo,int(s["start"])),end=min(hi,int(s["end"]))) for s in spans if int(s["end"])>=lo and int(s["start"])<=hi]
        base=[e for e in run["events"] if e["type"]=="bounce" and lo<=e["frame"]<=hi and e.get("ground_contact") in ("confirmed","estimated")]
        merged=sparse.merge(base,short.proposals(raw,spans,.15,1.5*scale,45*scale),scale)
        merged=sparse.merge(merged,sparse.sparse_proposals(raw,spans,8,scale),scale)
        merged=sparse.merge(merged,low.low_proposals(track,spans,scale),scale)
        marks=[e for e in r["events"] if e["kind"]=="bounce"]
        uncertain=[e["frame"] for e in r["events"] if e["kind"]=="uncertain"]
        m,_,_=short.evaluate(merged,marks,uncertain,3,15*scale)
        correct={id(e):marks[j]["frame"] for j,(e,d) in m.items()}
        for e in merged:
            if e.get("image_xy") is None:continue
            f=e["frame"]
            label=f"TP({correct[id(e)]})" if id(e) in correct else "uncertain" if any(abs(f-u)<=3 for u in uncertain) else "unmatched"
            jobs.append((f,e,label))
    if not jobs:raise SystemExit("No candidates")
    if len(jobs)>80:raise SystemExit("Use shorter review ranges (max 80 candidates)")
    from ultralytics import YOLO
    model=YOLO(str(a.model.resolve()))
    if model.task!="pose":raise SystemExit("Expected pose weights")
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit("Cannot open video")
    wanted={}
    for f,e,label in jobs:wanted.setdefault(f,[]).append((e,label))
    print(f"Pose audit: {len(wanted)} selected frames, no ball inference.",flush=True)
    try:
        for f in range(max(wanted)+1):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode frame {f}")
            if f not in wanted:continue
            if image.shape[:2]!=(h,w):raise RuntimeError("Dimensions mismatch")
            kwargs=dict(imgsz=960,conf=.5,verbose=False)
            if a.device is not None:kwargs["device"]=a.device
            result=model.predict(image,**kwargs)[0]
            if result.keypoints is None or result.boxes is None or result.keypoints.conf is None:
                poses=[]
            else:
                boxes=result.boxes.xyxy.cpu().numpy()
                points=result.keypoints.xy.cpu().numpy()
                confs=result.keypoints.conf.cpu().numpy()
                poses=list(zip(boxes,points,confs))
            for e,label in wanted[f]:
                evidence=[pose_evidence(e["image_xy"],b,k,c) for b,k,c in poses if len(k)>=17]
                evidence=[v for v in evidence if v["height"]>=20*scale and v["box_distance"]<=.65]
                evidence.sort(key=lambda v:min([x for x in (v["wrist"],v["arm"],v["ankle"]) if x is not None] or [99.]))
                print(f"Frame {f} | {label} | {e.get('source','short_turn')} | point={e['image_xy']}",flush=True)
                if not evidence:print("  No nearby reliable pose",flush=True)
                for v in evidence[:2]:
                    print(" ",{k:round(x,3) if isinstance(x,float) else x for k,x in v.items()},flush=True)
    finally:cap.release()
    print("Distances are ratios of person box height. Missing keypoints are None.")
    print("Arm extension is a reach proxy, NOT a detected paddle or proof of contact.")
    print("Audit only; no training, MP4, label or production changes.")


if __name__=="__main__":main()
