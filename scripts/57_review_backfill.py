"""Blind review of previously unlabeled backfill proposals. No inference or video export."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
import cv2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--proposals",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    proposals=json.loads(a.proposals.read_text())
    video=Path(report["video"]).expanduser().resolve()
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    w,h=int(meta["width"]),int(meta["height"])
    raw={int(r["frame"]):r["candidates"] for r in report["per_frame"]}
    track={int(r["f"]):r for r in run["ball"]}
    rows={int(r["frame"]):r for r in proposals["rows"] if r["sample_status"]=="unlabeled"}
    wanted=sorted(rows)
    if not wanted:print("No unlabeled proposals");return
    for f,r in rows.items():
        if f in track or not any(math.dist(q[:2],r["xy"])<.001 and abs(q[2]-r["confidence"])<.001 for q in raw.get(f,[])):
            raise SystemExit(f"Proposal does not match report at {f}")
    identity=dict(video=str(video),video_bytes=video.stat().st_size,width=w,height=h,proposals=[rows[f] for f in wanted])
    marks={}
    if a.output.exists():
        old=json.loads(a.output.read_text())
        if any(old.get(k)!=v for k,v in identity.items()):raise SystemExit("Existing review differs")
        marks={int(r["frame"]):r for r in old["labels"]}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(dict(identity,labels=[marks[f] for f in sorted(marks)]),indent=2))
        tmp.replace(a.output)
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit("Cannot open video")
    context={k for f in wanted for k in range(max(0,f-3),min(report["decoded_frames"],f+4))}
    cache={}
    try:
        for f in range(max(context)+1):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode frame {f}")
            if f in context:
                if image.shape[:2]!=(h,w):raise RuntimeError("Dimensions changed")
                cache[f]=image
    finally:cap.release()
    idx=next((i for i,f in enumerate(wanted) if f not in marks),0)
    offset=0;scale=min(1.,1200/w,680/h)
    dw,dh=round(w*scale),round(h*scale)
    win="Blind backfill review"
    def mark(kind,point=None):
        marks[wanted[idx]]=dict(frame=wanted[idx],kind=kind,image_xy=point);save()
    def mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN and offset==0 and 0<=x<dw and 0<=y<dh:
            mark("visible",[round(x*w/dw,2),round(y*h/dh,2)])
    cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE);cv2.setMouseCallback(win,mouse)
    print("Click actual ball center (target frame only) | N not visible | U unsure")
    print("A/D previous/next target | J/K context | R return to target | Q save/quit")
    print("No AI overlay. Mark only the rally ball, even when outside the court.",flush=True)
    try:
        while True:
            f=wanted[idx];k=f+offset
            image=cv2.resize(cache[k],(dw,dh)) if (dw,dh)!=(w,h) else cache[k].copy()
            m=marks.get(f,{})
            if offset==0 and m.get("kind")=="visible":
                x,y=m["image_xy"]
                cv2.drawMarker(image,(round(x*dw/w),round(y*dh/h)),(255,255,0),cv2.MARKER_CROSS,12,1)
            msg=f"{idx+1}/{len(wanted)} | target {f} | viewing {k} | {m.get('kind','unlabeled')} | done {len(marks)}"
            cv2.putText(image,msg,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(image,msg,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(win,image)
            key=cv2.waitKey(40)&255
            if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
            if key in (ord("n"),ord("N")) and offset==0:mark("invisible")
            if key in (ord("u"),ord("U")) and offset==0:mark("uncertain")
            if key in (ord("a"),ord("A")):idx=max(0,idx-1);offset=0
            if key in (ord("d"),ord("D")):idx=min(len(wanted)-1,idx+1);offset=0
            if key in (ord("j"),ord("J")) and offset>-3 and k-1 in cache:offset-=1
            if key in (ord("k"),ord("K")) and offset<3 and k+1 in cache:offset+=1
            if key in (ord("r"),ord("R")):offset=0
    finally:cv2.destroyAllWindows();save()
    radius=6*max(w,h)/1280.
    counts=Counter()
    for f in wanted:
        m=marks.get(f)
        err=None
        if not m:status="unreviewed"
        elif m["kind"]=="visible":
            err=math.dist(m["image_xy"],rows[f]["xy"])
            status="correct" if err<=radius else "wrong"
        else:status=m["kind"]
        counts[status]+=1
        print("Frame",f,"|",status,"| error px:",round(err,3) if err is not None else None)
    print(f"Reviewed {len(marks)}/{len(wanted)}; tolerance {radius:.2f}px")
    print("Backfill review:",dict(counts))
    print("Invisible or uncertain proposals are not verified correct.")
    if len(marks)!=len(wanted):print("PARTIAL: resume with same command")
    print("Saved:",a.output)

if __name__=="__main__":main()
