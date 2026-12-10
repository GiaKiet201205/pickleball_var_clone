"""Inspect deferred V8.2 candidates with exact-frame pose and bbox-bottom evidence.
No promotion of deferred events, no track or report changes, no line verdicts.
"""
import argparse
import json
import math
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.config import load_config,resolve
from pickvar.detectors import BallDetector
from pickvar.bounce_v81 import pose_evidence,volley_flag,player_flag
from pickvar.contact_proxy import boxes_at,estimate_bottom


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--review",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--frames",nargs="+",type=int)
    p.add_argument("--device",default=None)
    p.add_argument("--view",action="store_true")
    a=p.parse_args()
    if a.output.resolve() in (a.report.resolve(),a.review.resolve()):p.error("Separate output required")
    r=json.loads(a.report.read_text());m=json.loads(a.review.read_text())
    run=r["pipeline"]["unfiltered"];meta=run["meta"]
    video=Path(r["video"]).expanduser().resolve()
    w,h=int(meta["width"]),int(meta["height"]);scale=max(w,h)/1280.
    if not m.get("review_complete") or Path(m["video"]).resolve()!=video or m["video_bytes"]!=video.stat().st_size or (m["width"],m["height"])!=(w,h):
        raise SystemExit("Review/source mismatch")
    lo,hi=m["review_start"],m["review_end"]
    events=[e for e in run["bounce_v81"]["deferred"] if lo<=e["frame"]<=hi and (a.frames is None or e["frame"] in a.frames)]
    wanted={int(e["frame"]) for e in events}
    if not events or (a.frames is not None and wanted!=set(a.frames)):raise SystemExit("Requested deferred events not found")
    if len(wanted)>20:raise SystemExit("Select at most 20 candidate frames")
    track={int(b["f"]):b for b in run["ball"]}
    ac=load_config()["analyze"]
    pose_path=resolve(ac["pose_model"])
    if not pose_path.is_file():raise SystemExit("Missing existing pose weights: "+str(pose_path))
    from ultralytics import YOLO
    pose=YOLO(str(pose_path))
    detector=BallDetector(resolve(r["model"]),ac["ball_imgsz"],ac["ball_conf"],a.device)
    detector.configure_ball_search(dict(ac,ball_tiles=True))
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit("Cannot open video")
    context={k for f in wanted for k in range(max(lo,f-4),min(hi,f+4)+1)}
    images={};cache={}
    try:
        for f in range(max(context)+1):
            ok,im=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            if f in context:
                if im.shape[:2]!=(h,w):raise RuntimeError("Dimensions changed")
                if a.view:images[f]=im.copy()
            if f not in wanted:continue
            kw=dict(imgsz=960,conf=.5,verbose=False,classes=None,half=False,max_det=300)
            if a.device is not None:kw["device"]=a.device
            result=pose.predict(im,**kw)[0]
            poses=[] if result.keypoints is None or result.boxes is None or result.keypoints.conf is None else list(zip(result.boxes.xyxy.cpu().numpy(),result.keypoints.xy.cpu().numpy(),result.keypoints.conf.cpu().numpy()))
            cache[f]=(poses,boxes_at(detector,im))
    finally:cap.release()
    rows=[]
    for e in events:
        f=int(e["frame"]);poses,boxes=cache[f]
        nearby=[]
        for b,k,c in poses:
            if len(k)<17:continue
            v=pose_evidence(e["image_xy"],b,k,c)
            if v["height"]>=20*scale and v["box_distance"]<=.65:
                nearby.append(dict(v,volley_flag=volley_flag(e,[(b,k,c)],scale),
                                   keypoints=k.tolist(),keypoint_conf=c.tolist()))
        flag,detail=player_flag(e,poses,track,scale)
        proxy=estimate_bottom(e,track.get(f),boxes,scale)
        marks=[q for q in m["events"] if q["kind"]=="bounce" and abs(q["frame"]-f)<=3 and
               (q.get("image_xy") is None or math.dist(q["image_xy"],e["image_xy"])<=15*scale)]
        manual=min(marks,key=lambda q:abs(q["frame"]-f),default=None)
        click=manual.get("image_xy") if manual else None
        bottom=proxy.get("contact_image_xy")
        row=dict(frame=f,source=e["source"],deferred_reason=e.get("review_reason"),
                 candidate=e["image_xy"],manual=manual,nearby_pose=nearby,
                 player_flag=flag,volley_flag=volley_flag(e,poses,scale),proxy=proxy,
                 candidate_error_px=math.dist(e["image_xy"],click) if click else None,
                 proxy_error_px=math.dist(bottom,click) if click and bottom else None,
                 review_only=True,verdict="UNKNOWN")
        rows.append(row)
        print("Frame",f,"| deferred:",row["deferred_reason"],"| manual match:",manual,"| player:",flag,"| volley:",row["volley_flag"],flush=True)
        for v in nearby:
            print("  pose:",{k:round(x,3) if isinstance(x,float) else x for k,x in v.items() if k not in ("keypoints","keypoint_conf")},flush=True)
        print("  proxy:",proxy["status"],bottom,"| candidate error:",row["candidate_error_px"],"| proxy error:",row["proxy_error_px"],flush=True)
    if a.view:
        win="Deferred bounce evidence";cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1200,680)
        i=0;k=rows[i]["frame"];overlay=True
        print("V toggle evidence | J/K context | R event frame | A/D previous/next event | Q close",flush=True)
        try:
            while True:
                row=rows[i];f=row["frame"];im=images[k].copy()
                def marker(xy,color):
                    if xy is not None:cv2.drawMarker(im,tuple(np.rint(xy).astype(int)),color,cv2.MARKER_CROSS,13,1)
                if overlay:
                    t=track.get(k)
                    if t and t.get("state")=="det":marker([t["x"],t["y"]],(255,220,0))
                    if k==f:
                        marker(row["candidate"],(255,0,255))
                        marker(row["proxy"].get("contact_image_xy"),(0,255,0))
                        if row["manual"]:marker(row["manual"].get("image_xy"),(0,255,255))
                        for v in row["nearby_pose"]:
                            x,y,X,Y=np.rint(v["box"]).astype(int)
                            cv2.rectangle(im,(x,y),(X,Y),(255,100,0),1)
                            pts=np.asarray(v["keypoints"]);cs=v["keypoint_conf"]
                            for j,l in ((7,9),(8,10)):
                                if min(cs[j],cs[l])>=.35:
                                    a0,b0=pts[j],pts[l];end=b0+.75*(b0-a0)
                                    cv2.line(im,tuple(np.rint(a0).astype(int)),tuple(np.rint(end).astype(int)),(0,150,255),2)
                for j,msg in enumerate([f"Event {f} | frame {k} | {row['deferred_reason']} | overlay {overlay}",
                                         "Cyan track | magenta candidate | green proxy | yellow manual | orange arm reach",
                                         "V toggle | J/K context | R reset | A/D events | Q close"]):
                    cv2.putText(im,msg,(10,22+23*j),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,0,0),4,cv2.LINE_AA)
                    cv2.putText(im,msg,(10,22+23*j),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow(win,im);key=cv2.waitKey(0)&255
                if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
                if key==ord("v"):overlay=not overlay
                elif key==ord("j") and k>f-4 and k-1 in images:k-=1
                elif key==ord("k") and k<f+4 and k+1 in images:k+=1
                elif key==ord("r"):k=f
                elif key in (ord("a"),ord("d")):i=max(0,min(len(rows)-1,i+(-1 if key==ord("a") else 1)));k=rows[i]["frame"]
        finally:cv2.destroyAllWindows()
    out=dict(rows=rows,review_only=True,note="Pose proximity and bbox bottom are image evidence only. Deferred candidates unchanged. No IN/OUT.")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
    print("Saved:",a.output);print(out["note"])

if __name__=="__main__":main()
