"""Targeted crop inference audit around a missing ball interval. No track mutation."""
import argparse
import json
import math
from pathlib import Path
from collections import Counter
import cv2
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--frame",required=True,type=int)
    p.add_argument("--radius",type=int,default=6)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",default=None)
    p.add_argument("--view",action="store_true")
    a=p.parse_args()
    r=json.loads(a.report.read_text());run=r["pipeline"]["unfiltered"];meta=run["meta"]
    w,h=int(meta["width"]),int(meta["height"]);scale=max(w,h)/1280.
    track={int(b["f"]):b for b in run["ball"]}
    raw={int(b["frame"]):b["candidates"] for b in r["per_frame"]}
    span=next((s for s in meta["analysis_spans"] if s["start"]<=a.frame<=s["end"]),None)
    if span is None or not 0<=a.radius<=12:raise SystemExit("Invalid target or radius")
    lo=max(span["start"],a.frame-a.radius);hi=min(span["end"],a.frame+a.radius)
    anchor=next((track[k] for k in range(a.frame-1,max(span["start"]-1,a.frame-9),-1)
                 if track.get(k,{}).get("state")=="det"),None)
    if anchor is None:raise SystemExit("No measured preceding anchor within 8 frames")
    # Fix the crop at an actual preceding measurement. Never use manual labels,
    # a guessed bounce point, or the unrelated highest-confidence raw object.
    cx,cy=anchor["x"],anchor["y"]
    def bounds(side):
        side=max(32,min(w,h,round(side*scale)))
        x=max(0,min(w-side,round(cx-side/2)))
        y=max(0,min(h-side,round(cy-side/2)))
        return x,y,x+side,y+side
    rois=[bounds(160),bounds(256)]
    model_path=Path(r["model"]).expanduser()
    if not model_path.is_file():raise SystemExit("Existing ball weights not found: "+str(model_path))
    from ultralytics import YOLO
    model=YOLO(str(model_path))
    cap=cv2.VideoCapture(r["video"])
    if not cap.isOpened():raise SystemExit("Cannot open video")
    print("Anchor:",anchor["f"],[cx,cy],"| ROI:",rois,"| frames:",lo,hi,flush=True)
    rows=[];images={}
    try:
        for f in range(hi+1):
            ok,im=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            if f<lo:continue
            if im.shape[:2]!=(h,w):raise RuntimeError("Dimensions mismatch")
            candidates=[]
            for x1,y1,x2,y2 in rois:
                crop=im[y1:y2,x1:x2]
                kw=dict(imgsz=640,conf=.03,verbose=False,max_det=15,half=False)
                if a.device is not None:kw["device"]=a.device
                result=model.predict(crop,**kw)[0]
                if result.boxes is None:continue
                for box,c in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy()):
                    x,y,X,Y=map(float,box)
                    if min(x,y,x2-x1-X,y2-y1-Y)<1:continue
                    candidates.append(dict(xy=[x1+(x+X)/2,y1+(y+Y)/2],conf=float(c),
                                           bbox=[x1+x,y1+y,x1+X,y1+Y],roi_width=x2-x1))
            kept=[]
            for item in sorted(candidates,key=lambda q:q["conf"],reverse=True):
                if not any(math.dist(item["xy"],q["xy"])<=3*scale for q in kept):kept.append(item)
            row=dict(frame=f,raw=raw.get(f,[]),track=track.get(f),roi_candidates=kept)
            rows.append(row)
            x,y,X,Y=rois[-1];images[f]=im[y:Y,x:X].copy()
            print("Frame",f,"| raw:",len(row["raw"]),"| ROI:",
                  [[round(q["xy"][0],2),round(q["xy"][1],2),round(q["conf"],3),q["roi_width"]] for q in kept],flush=True)
    finally:cap.release()
    marks={};review_complete=False
    if a.view:
        i=0;overlay=False;win="ROI ball recovery audit";display=640
        x,y,X,Y=rois[-1];rw,rh=X-x,Y-y
        def mouse(event,px,py,flags,param):
            if event==cv2.EVENT_LBUTTONDOWN and 0<=px<display and 0<=py<display:
                marks[rows[i]["frame"]]=dict(kind="visible",image_xy=[x+px*rw/display,y+py*rh/display])
        cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE);cv2.setMouseCallback(win,mouse)
        print("Click real BALL CENTER (not floor) | N invisible | U unsure | V overlay | A/D frame | Q save",flush=True)
        try:
            while True:
                row=rows[i];f=row["frame"]
                im=cv2.resize(images[f],(display,display),interpolation=cv2.INTER_NEAREST)
                def point(xy):return (round((xy[0]-x)*display/rw),round((xy[1]-y)*display/rh))
                if overlay:
                    for q in row["roi_candidates"]:
                        px,py=point(q["xy"]);cv2.circle(im,(px,py),8,(0,255,0),1)
                        cv2.putText(im,f"{q['conf']:.2f}",(px+9,py),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
                m=marks.get(f)
                if m and m["kind"]=="visible":cv2.drawMarker(im,point(m["image_xy"]),(0,255,255),cv2.MARKER_CROSS,14,1)
                panel=np.zeros((display+75,display,3),np.uint8);panel[:display]=im
                lines=[f"Frame {f} | {i+1}/{len(rows)} | {m['kind'] if m else 'unlabeled'} | overlay {overlay}",
                       "Click center | N invisible | U unsure | V toggle",
                       "A/D frame | Q save"]
                for j,msg in enumerate(lines):cv2.putText(panel,msg,(8,display+19+j*23),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow(win,panel);k=cv2.waitKey(40)&255
                if k in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
                if k in (ord("n"),ord("u")):marks[f]=dict(kind="invisible" if k==ord("n") else "uncertain")
                elif k==ord("v"):overlay=not overlay
                elif k in (ord("a"),ord("d")):i=max(0,min(len(rows)-1,i+(-1 if k==ord("a") else 1)))
        finally:cv2.destroyAllWindows()
        review_complete=len(marks)==len(rows)
    counts=Counter()
    for row in rows:
        f=row["frame"];m=marks.get(f);row["manual"]=m
        if not m:counts["unlabeled"]+=1;continue
        counts[m["kind"]]+=1
        if m["kind"]!="visible":continue
        q=min(row["roi_candidates"],key=lambda q:math.dist(q["xy"],m["image_xy"]),default=None)
        dist=math.dist(q["xy"],m["image_xy"]) if q else None
        row["nearest_roi_error_px"]=dist
        raw_hit=any(math.dist(q[:2],m["image_xy"])<=6*scale for q in row["raw"])
        hit=dist is not None and dist<=6*scale
        counts["raw_hit"]+=int(raw_hit);counts["roi_hit"]+=int(hit)
        counts["new_hit"]+=int(hit and not raw_hit)
        print("Review",f,"| raw hit:",raw_hit,"| ROI hit:",hit,"| error:",None if dist is None else round(dist,2),flush=True)
    out=dict(video=r["video"],anchor_frame=anchor["f"],roi_bounds=rois,rows=rows,
             review_complete=review_complete,counts=dict(counts),review_only=True,
             note="Targeted development audit. ROI detections not automatically associated, no track or bounce changes.")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
    print("Review complete:",review_complete,"| counts:",dict(counts));print("Saved:",a.output);print(out["note"])

if __name__=="__main__":main()
