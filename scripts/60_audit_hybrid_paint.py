"""Court-only hybrid paint audit. V1 first, V2 only on failure; no production changes."""
import argparse
import json
import sys
from pathlib import Path
from collections import Counter
from importlib import import_module
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.config import load_config
from pickvar.primary_view import PrimaryViewGate
from pickvar.near_court import NearCourtTracker
from pickvar.near_paint import experimental_snapshot
from pickvar.near_paint_local import refine_local
draw_near=import_module("59_compare_local_paint").draw_near


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",required=True)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--max-frames",type=int,default=600)
    p.add_argument("--count",type=int,default=8)
    p.add_argument("--view",action="store_true")
    a=p.parse_args()
    if a.max_frames<1 or a.count<1:p.error("positive max-frames and count required")
    cap=cv2.VideoCapture(a.video)
    if not cap.isOpened():raise SystemExit("Cannot open video")
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.
    cfg=load_config()["analyze"]
    gate=PrimaryViewGate(fps,"side")
    near=NearCourtTracker(fps,view="side",full_court=cfg.get("side_court_scope","near")=="full",stabilize=True)
    near.interval=gate.interval
    rows=[];frames=Counter();refreshes=Counter();current=None;scene=None
    try:
        for f in range(a.max_frames):
            ok,image=cap.read()
            if not ok:break
            accepted=gate.update(f,image)
            if gate.changed:near.reset_geometry()
            if gate.scene_id!=scene or not accepted:current=None
            scene=gate.scene_id
            if not accepted:
                near.current=None;frames["skipped"]+=1
                continue
            if gate.last_check==f:base,changed=near.update(f,image,detected=gate.detected)
            else:base,changed=near.update(f,image)
            near.history.clear()
            if base is None:
                current=None;frames["accepted_no_court"]+=1;continue
            if changed:
                v1,d1=experimental_snapshot(image,base)
                d2=None
                if v1 is not None:fit=v1;state="V1"
                else:
                    fit,d2=refine_local(image,base)
                    state="V2" if fit is not None else "FAILED"
                current=state
                refreshes[state]+=1
                rows.append(dict(frame=f,scene_id=scene,state=state,original=base,projection=fit,
                                 v1=d1,v2=d2))
                if state!="V1":
                    print("Frame",f,"|",state,"| V1:",d1.get("failed"),"| V2:",(d2 or {}).get("failed","ok"),
                          "| missing:",(d2 or {}).get("missing"),flush=True)
            frames[current or "no_fresh_fit"]+=1
    finally:cap.release()
    print("Refresh counts:",dict(refreshes),flush=True)
    print("Frame counts:",dict(frames),flush=True)
    if not rows:print("No eligible court refreshes")
    marks=[]
    if a.view and rows:
        # Re-decode only selected refreshes, so no image files or big frame cache.
        n=min(a.count,len(rows))
        chosen={rows[(2*i+1)*len(rows)//(2*n)]["frame"]:rows[(2*i+1)*len(rows)//(2*n)] for i in range(n)}
        cap=cv2.VideoCapture(a.video)
        if not cap.isOpened():raise SystemExit("Cannot reopen video")
        win="Near paint Hybrid audit"
        cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1200,680)
        print("V switch Hybrid/Original/Raw | 1 aligned | L wrong or missing | U unsure | D skip | Q finish",flush=True)
        stop=False
        try:
            for f in range(max(chosen)+1):
                ok,image=cap.read()
                if not ok:raise RuntimeError(f"Cannot decode {f}")
                if f not in chosen:continue
                row=chosen[f];mode=0
                while True:
                    vis=image.copy()
                    if mode==0:draw_near(vis,row["projection"],(0,255,0))
                    elif mode==1:draw_near(vis,row["original"],(0,220,255))
                    for j,msg in enumerate([f"Frame {f} | {['HYBRID','ORIGINAL','RAW'][mode]} | {row['state']}",
                                            "V switch | 1 aligned | L wrong/missing | U unsure | D skip | Q finish"]):
                        cv2.putText(vis,msg,(12,25+25*j),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4,cv2.LINE_AA)
                        cv2.putText(vis,msg,(12,25+25*j),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                    cv2.imshow(win,vis);k=cv2.waitKey(0)&255
                    if k in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:
                        stop=True;break
                    if k in (ord("v"),ord("V")):mode=(mode+1)%3
                    if k in (ord("d"),ord("D")):break
                    if k in (ord("1"),ord("l"),ord("L"),ord("u"),ord("U")):
                        if mode!=0:
                            print("Switch to HYBRID before marking",flush=True);continue
                        label="aligned" if k==ord("1") else "wrong_or_missing" if k in (ord("l"),ord("L")) else "uncertain"
                        if label=="aligned" and row["projection"] is None:
                            print("No hybrid projection; mark wrong/missing or uncertain",flush=True);continue
                        marks.append(dict(frame=f,state=row["state"],label=label));break
                if stop:break
        finally:cap.release();cv2.destroyAllWindows()
    out=dict(video=a.video,refresh_counts=dict(refreshes),frame_counts=dict(frames),
             refreshes=rows,review=marks,review_counts=dict(Counter(r["label"] for r in marks)),
             review_only=True,note="Fitting availability is not line accuracy. No production changes or verdicts.")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
    print("Review:",marks)
    print("Review counts:",out["review_counts"])
    print("Saved:",a.output)
    print(out["note"])

if __name__=="__main__":main()
