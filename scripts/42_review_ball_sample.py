"""Blind, uniformly sampled ball-center review of a cached diagnostics report.
No inference, training data changes, or video export. Labels stay in outputs.
"""
import argparse
import json
import math
from pathlib import Path
import cv2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--count",type=int,default=60)
    a=p.parse_args()
    if not 1<=a.count<=120:p.error("count must be 1..120")
    r=json.loads(a.report.read_text())
    video=Path(r["video"]).expanduser().resolve()
    run=r["pipeline"]["unfiltered"];meta=run["meta"]
    w,h=int(meta["width"]),int(meta["height"])
    raw={int(x["frame"]):x["candidates"] for x in r["per_frame"]}
    track={int(x["f"]):x for x in run["ball"]}
    frames=sorted(raw)
    if not frames:raise SystemExit("No cached frames")
    n=min(a.count,len(frames))
    wanted=[frames[(2*i+1)*len(frames)//(2*n)] for i in range(n)]
    identity=dict(video=str(video),video_bytes=video.stat().st_size,width=w,height=h,frames=wanted)
    marks={}
    if a.output.exists():
        old=json.loads(a.output.read_text())
        if any(old.get(k)!=v for k,v in identity.items()):
            raise SystemExit("Existing review differs; use a different output path")
        marks={int(e["frame"]):e for e in old["labels"]}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(dict(identity,labels=[marks[f] for f in sorted(marks)]),indent=2))
        tmp.replace(a.output)
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit("Cannot open video")
    cache={};requested=set(wanted)
    try:
        for f in range(wanted[-1]+1):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            if f in requested:
                if image.shape[:2]!=(h,w):raise RuntimeError("Dimension mismatch")
                cache[f]=image
    finally:cap.release()
    idx=next((i for i,f in enumerate(wanted) if f not in marks),0)
    scale=min(1.,1200/w,680/h)
    dw,dh=max(1,round(w*scale)),max(1,round(h*scale))
    win="Blind ball center review"
    def mark(kind,point=None):
        f=wanted[idx]
        marks[f]=dict(frame=f,kind=kind,image_xy=point)
        save()
    def mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN and 0<=x<dw and 0<=y<dh:
            mark("visible",[round(x*w/dw,2),round(y*h/dh,2)])
    cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win,mouse)
    print("Click actual ball center | N invisible | U uncertain | D/A next/prev | Q save/quit",flush=True)
    print("No AI overlays. Mark the rally ball only; use U when unsure.",flush=True)
    try:
        while True:
            f=wanted[idx]
            image=cv2.resize(cache[f],(dw,dh)) if (dw,dh)!=(w,h) else cache[f].copy()
            label=marks.get(f,{})
            if label.get("kind")=="visible":
                x,y=label["image_xy"]
                cv2.drawMarker(image,(round(x*dw/w),round(y*dh/h)),(255,255,0),cv2.MARKER_CROSS,12,1)
            msg=f"{idx+1}/{n} | frame {f} | {label.get('kind','unlabeled')} | reviewed {len(marks)}/{n}"
            cv2.putText(image,msg,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(image,msg,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(win,image)
            key=cv2.waitKey(40)&255
            if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
            if key in (ord("n"),ord("N")):mark("invisible")
            if key in (ord("u"),ord("U")):mark("uncertain")
            if key in (ord("a"),ord("A")):idx=max(0,idx-1)
            if key in (ord("d"),ord("D")):idx=min(n-1,idx+1)
    finally:
        cv2.destroyAllWindows()
        save()
    radius=6*max(w,h)/1280.
    c=dict(visible=0,invisible=0,uncertain=0,raw_hit=0,raw_wrong=0,
           track_correct=0,track_wrong=0,track_missing=0,track_on_invisible=0,
           correct_det=0,correct_interp=0,raw_miss_visible=0,raw_hit_track_fail=0)
    print(f"\nReviewed {len(marks)}/{n}; center tolerance {radius:.2f}px; {a.output}")
    for f in wanted:
        m=marks.get(f)
        if not m:continue
        kind=m["kind"];c[kind]+=1
        t=track.get(f)
        if kind=="uncertain":continue
        if kind=="invisible":
            c["track_on_invisible"]+=int(t is not None)
            c["raw_wrong"]+=len(raw[f])
            continue
        point=m["image_xy"]
        hits=sum(math.dist(q[:2],point)<=radius for q in raw[f])
        c["raw_hit"]+=int(hits>0)
        c["raw_wrong"]+=len(raw[f])-hits
        correct=t is not None and math.dist([t["x"],t["y"]],point)<=radius
        if correct:
            c["track_correct"]+=1
            if t["state"] in ("det","interp"):c["correct_"+t["state"]]+=1
        else:
            c["track_missing" if t is None else "track_wrong"]+=1
            c["raw_hit_track_fail"]+=int(hits>0)
            print(f"  Tracker miss/wrong frame {f}: raw_hit={bool(hits)} center={point}")
        c["raw_miss_visible"]+=int(hits==0)
    def ratio(x,y):return f"{100*x/y:.1f}%" if y else "N/A"
    tp=c["track_correct"];fp=c["track_wrong"]+c["track_on_invisible"]
    print("Counts:",c)
    print("Raw YOLO visible-ball recall:",ratio(c["raw_hit"],c["visible"]))
    print("Tracking point precision:",ratio(tp,tp+fp))
    print("Tracking point recall:",ratio(tp,c["visible"]))
    if len(marks)!=n:print("PARTIAL REVIEW: rerun same command to resume")
    print("Sample metrics only; invisible frames mean no reliably visible rally ball. No IN/OUT evaluation.")


if __name__=="__main__":main()
