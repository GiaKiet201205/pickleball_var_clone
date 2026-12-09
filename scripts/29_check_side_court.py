"""Inspect the actual Side court gate and automatic projection without YOLO or video exports."""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from pickvar.config import load_config
from pickvar.primary_view import PrimaryViewGate
from pickvar.near_court import NearCourtTracker
from pickvar.court import CourtHomography, court_segments


def draw(frame, projection):
    if projection is None:
        return
    H = CourtHomography(np.asarray(projection["H"]))
    h,w = frame.shape[:2]
    color = (0, 180, 255) if projection.get("geometry_held") else (255, 220, 40)
    for a,b in court_segments():
        pts = H.court_to_image([a,b])
        if not np.isfinite(pts).all() or np.max(np.abs(pts)) > 1e6:
            continue
        p,q = np.rint(pts).astype(int).tolist()
        ok,p,q = cv2.clipLine((0,0,w,h),tuple(p),tuple(q))
        if ok:
            cv2.line(frame,p,q,color,2,cv2.LINE_AA)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",required=True)
    parser.add_argument("--max-frames",type=int,default=600,help="0 = entire video")
    parser.add_argument("--no-view",action="store_true",help="Count states without GUI")
    parser.add_argument("--legacy",action="store_true",help="Use the original per-refresh geometry without temporal stabilization")
    a=parser.parse_args()
    if a.max_frames<0:
        parser.error("--max-frames must be nonnegative")
    cfg=load_config()["analyze"]
    cap=cv2.VideoCapture(a.video)
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Cannot open video")
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.
    primary=PrimaryViewGate(fps,"side")
    near=NearCourtTracker(fps,view="side",full_court=cfg.get("side_court_scope","near")=="full",stabilize=not a.legacy)
    if not a.legacy:
        near.interval=primary.interval
    print("Court mode:", "legacy" if a.legacy else "temporal lock (with provisional preview)", flush=True)
    counts=Counter();f=0;paused=False
    window="Side court check"
    if not a.no_view:
        cv2.namedWindow(window,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window,1200,680)
        print("Space pause/resume | D next frame | Q/ESC quit | no video saved",flush=True)
    try:
        while not a.max_frames or f<a.max_frames:
            ok,frame=cap.read()
            if not ok:
                break
            accepted=primary.update(f,frame)
            if primary.changed:
                near.reset_geometry()
            if not accepted:
                near.current=None
                near.history[f]=None
                projection=None
                state="SKIPPED: "+primary.reason
                counts["skipped"]+=1
            else:
                if primary.last_check==f:
                    projection,_=near.update(f,frame,detected=primary.detected)
                else:
                    projection,_=near.update(f,frame)
                if projection is None:
                    state="COURT UNAVAILABLE: "+near.stability_state
                    counts["accepted_no_court"]+=1
                elif projection.get("geometry_held"):
                    state="HELD GEOMETRY: "+near.stability_state
                    counts["held"]+=1
                else:
                    state="COURT AVAILABLE: "+near.stability_state
                    counts["court"]+=1
            # This viewer does not need old snapshots: keep RAM bounded.
            near.history.clear()
            f+=1
            if a.no_view:
                continue
            if projection is None and accepted and not a.legacy and near.provisional is not None:
                draw(frame,{"H":near.provisional.projection().H.tolist(),"geometry_held":True})
                state="PROVISIONAL - NOT LOCKED"
            else:
                draw(frame,projection)
            cv2.putText(frame,f"Frame {f-1} | {(f-1)/fps:.2f}s | {state}",(15,32),
                        cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(frame,f"Frame {f-1} | {(f-1)/fps:.2f}s | {state}",(15,32),
                        cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(window,frame)
            stop=False
            while True:
                key=cv2.waitKey(40 if paused else max(1,round(1000/fps))) & 0xff
                if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                    stop=True;break
                if key==32:
                    paused=not paused
                if key in (ord("d"),ord("D")):
                    paused=True;break
                if not paused:
                    break
            if stop:
                break
    finally:
        cap.release()
        if not a.no_view:
            cv2.destroyAllWindows()
    print(f"Reviewed {f} frames; detected/retained court={counts['court']}; held={counts['held']}; accepted without court={counts['accepted_no_court']}; skipped={counts['skipped']}")
    print(f"Rejected geometry updates: {near.rejected_updates}")
    print("Court availability is not geometry accuracy. Projected lines must be visually checked, especially the near half.")
    print("No YOLO inference, calibration writes or MP4 exports.")


if __name__=="__main__":
    main()
