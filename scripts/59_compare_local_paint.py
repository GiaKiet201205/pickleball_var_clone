"""Compare original near paint with local-contrast fitting, no YOLO or video export."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.config import load_config
from pickvar.primary_view import PrimaryViewGate
from pickvar.near_court import NearCourtTracker
from pickvar.court import CourtHomography,COURT_W,NVZ_Y0,NET_Y
from pickvar.near_paint_local import compare


def draw_near(image,projection,color):
    if projection is None:return
    h=CourtHomography(projection["H"])
    segments=[([0,0],[COURT_W,0]),([0,NVZ_Y0],[COURT_W,NVZ_Y0]),
              ([0,0],[0,NET_Y]),([COURT_W,0],[COURT_W,NET_Y])]
    for a,b in segments:
        pts=h.court_to_image([a,b])
        if np.isfinite(pts).all() and np.max(np.abs(pts))<1e6:
            p,q=np.rint(pts).astype(int)
            cv2.line(image,tuple(p),tuple(q),color,1,cv2.LINE_AA)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--count",type=int,default=8)
    p.add_argument("--view",action="store_true")
    a=p.parse_args()
    report=json.loads(a.report.read_text());run=report["pipeline"]["unfiltered"];meta=run["meta"]
    candidates=sorted(int(k) for k,v in run["near_paint"]["snapshots"].items()
                      if v.get("state") in ("REFINED","FALLBACK") and v.get("detail"))
    if not candidates or a.count<1:raise SystemExit("No paint refreshes or invalid count")
    n=min(a.count,len(candidates))
    wanted={candidates[(2*i+1)*len(candidates)//(2*n)] for i in range(n)}
    cap=cv2.VideoCapture(report["video"])
    if not cap.isOpened():raise SystemExit("Cannot open video")
    fps=float(meta["fps"]);cfg=load_config()["analyze"]
    gate=PrimaryViewGate(fps,"side")
    near=NearCourtTracker(fps,view="side",full_court=cfg.get("side_court_scope","near")=="full",stabilize=True)
    near.interval=gate.interval
    rows=[];summary=Counter();marks=[];show=a.view
    try:
        for f in range(max(wanted)+1):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            if image.shape[:2]!=(meta["height"],meta["width"]):raise RuntimeError("Dimensions mismatch")
            accepted=gate.update(f,image)
            if gate.changed:near.reset_geometry()
            if not accepted:near.current=None;projection=None
            elif gate.last_check==f:projection,_=near.update(f,image,detected=gate.detected)
            else:projection,_=near.update(f,image)
            near.history.clear()
            if f not in wanted:continue
            if projection is None:
                print("Frame",f,"no replay geometry",flush=True)
                summary["no_replay_geometry"]+=1;continue
            v1,d1,v2,d2=compare(image,projection)
            row=dict(frame=f,v1=d1,v2=d2,v1_ok=v1 is not None,v2_ok=v2 is not None,
                     original_projection=projection,v1_projection=v1,v2_projection=v2)
            rows.append(row)
            summary["v1_ok" if v1 is not None else "v1_failed"]+=1
            summary["v2_ok" if v2 is not None else "v2_failed"]+=1
            for name,detail in d2.get("lines",{}).items():
                summary[name+"_ok" if "failed" not in detail else name+"_failed"]+=1
            print("Frame",f,"| V1:",d1.get("failed","ok"),"| V2:",d2.get("failed","ok"),
                  "| shift:",d2.get("near_shift_px"),flush=True)
            for name,d in d2.get("lines",{}).items():
                print(" ",name,d.get("failed","ok"),"samples:",d.get("samples"),
                      "offset:",([round(x,2) for x in d["offset_px"]] if isinstance(d.get("offset_px"),(list,tuple)) else d.get("offset_px")),
                      "width:",d.get("median_width_px"),flush=True)
            if not show:continue
            cv2.namedWindow("Near paint V2 comparison",cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Near paint V2 comparison",1200,680)
            modes=["original","v1","v2","raw"];i=2
            while True:
                mode=modes[i];vis=image.copy()
                if mode=="original":draw_near(vis,projection,(0,220,255))
                elif mode=="v1":draw_near(vis,v1,(255,220,0))
                elif mode=="v2":
                    if v2 is not None:draw_near(vis,v2,(0,255,0))
                    else:
                        for d in d2.get("lines",{}).values():
                            if "endpoints" in d:
                                q=np.rint(d["endpoints"]).astype(int)
                                cv2.line(vis,tuple(q[0]),tuple(q[1]),(0,255,0),1,cv2.LINE_AA)
                state=("OK" if v2 is not None else "PARTIAL/FAILED") if mode=="v2" else ("OK" if v1 is not None else "FAILED") if mode=="v1" else ""
                for j,msg in enumerate([f"Frame {f} | {mode} | {state}",
                                         "V switch | L mark wrong | D next | Q close"]):
                    cv2.putText(vis,msg,(12,25+25*j),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4,cv2.LINE_AA)
                    cv2.putText(vis,msg,(12,25+25*j),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow("Near paint V2 comparison",vis);key=cv2.waitKey(0)&255
                if key in (27,ord("q")) or cv2.getWindowProperty("Near paint V2 comparison",cv2.WND_PROP_VISIBLE)<1:
                    show=False;cv2.destroyAllWindows();break
                if key==ord("v"):i=(i+1)%len(modes)
                if key==ord("l"):marks.append(dict(frame=f,mode=mode))
                if key in (ord("d"),32):break
    finally:
        cap.release()
        if a.view:cv2.destroyAllWindows()
    out=dict(rows=rows,summary=dict(summary),marked_wrong=marks,
             note="Local contrast centres only, not verified edges or certified geometry. No production changes.")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
    print("Summary:",out["summary"]);print("Marked wrong:",marks);print("Saved:",a.output)

if __name__=="__main__":main()
