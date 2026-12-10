"""Compare the existing adaptive court lock with a frozen anchor in one viewer.
No YOLO, calibration changes, production changes or video export.
The frozen anchor is a visual experiment, not a certified court plane.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from importlib import import_module

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from pickvar.primary_view import PrimaryViewGate
from pickvar.near_court import NearCourtTracker,DetectedCourt
draw=import_module("29_check_side_court").draw


class FrozenAnchorTracker(NearCourtTracker):
    def _stabilize_detection(self,detected,frame,f):
        result=super()._stabilize_detection(detected,frame,f)
        if self._anchor is None:return result
        self._stable_corners=self._anchor.copy()
        if result is None:return None
        residual=float(np.linalg.norm(np.asarray(detected.corners)-self._anchor,axis=1).max())
        return DetectedCourt(self._anchor.copy(),result.quality,dict(result.supports),
                             max(float(result.pixel_uncertainty),residual))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",required=True)
    p.add_argument("--max-frames",type=int,default=600)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    if a.max_frames<0:p.error("max-frames must be nonnegative")
    cap=cv2.VideoCapture(a.video)
    if not cap.isOpened():raise SystemExit("Cannot open video")
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.
    gate=PrimaryViewGate(fps,"side")
    trackers={"adaptive":NearCourtTracker(fps,view="side",stabilize=True),
              "frozen":FrozenAnchorTracker(fps,view="side",stabilize=True)}
    for t in trackers.values():t.interval=gate.interval
    counts={name:Counter() for name in trackers}
    refreshes=[];marks={};f=0;mode="adaptive";paused=False;stop=False
    window="Court lock comparison"
    cv2.namedWindow(window,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window,1200,680)
    print("Space pause/play | D next frame | V toggle adaptive/frozen | L mark bad alignment | Q quit",flush=True)
    print("Same source and primary-view gate; frozen is experimental. Mark the mode that is wrong.",flush=True)
    def displacement(a,b):
        if a is None or b is None:return None
        return round(float(np.linalg.norm(np.asarray(a)-np.asarray(b),axis=1).max()),2)
    try:
        while not a.max_frames or f<a.max_frames:
            ok,image=cap.read()
            if not ok:break
            accepted=gate.update(f,image)
            projections={};states={};changed=gate.changed
            for name,t in trackers.items():
                if gate.changed:t.reset_geometry()
                if not accepted:
                    t.current=None;projection=None;state="SKIPPED"
                else:
                    if gate.last_check==f:projection,updated=t.update(f,image,detected=gate.detected)
                    else:projection,updated=t.update(f,image)
                    changed=changed or updated
                    state=("HELD" if projection.get("geometry_held") else "LOCKED") if projection else ("PROVISIONAL" if t.provisional is not None else "UNAVAILABLE")
                t.history.clear()
                projections[name]=projection;states[name]=state;counts[name][state]+=1
            drift=displacement(trackers["adaptive"]._stable_corners,trackers["adaptive"]._anchor)
            separation=displacement(projections["adaptive"]["corners"] if projections["adaptive"] else None,
                                    projections["frozen"]["corners"] if projections["frozen"] else None)
            if changed:
                refreshes.append(dict(frame=f,scene=gate.scene_id,states=dict(states),adaptive_anchor_drift_px=drift,mode_difference_px=separation,
                     raw_anchor_difference_px=displacement(gate.detected.corners if gate.last_check==f and gate.detected is not None else None,trackers["adaptive"]._anchor)))
            while True:
                vis=image.copy();t=trackers[mode];projection=projections[mode]
                if projection is None and accepted and t.provisional is not None:
                    draw(vis,{"H":t.provisional.projection().H.tolist(),"geometry_held":True})
                else:draw(vis,projection)
                lines=[f"Frame {f} | {mode.upper()} | {states[mode]} | scene {gate.scene_id}",
                       f"Adaptive drift: {drift} px | Difference: {separation} px",
                       "V switch | L mark wrong | Space pause/play | D next | Q quit"]
                for i,line in enumerate(lines):
                    y=28+i*25
                    cv2.putText(vis,line,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.62,(0,0,0),4,cv2.LINE_AA)
                    cv2.putText(vis,line,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow(window,vis)
                key=cv2.waitKey(40 if paused else max(1,round(1000/fps)))&255
                if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                    stop=True;break
                if key in (ord("v"),ord("V")):
                    mode="frozen" if mode=="adaptive" else "adaptive";paused=True;continue
                if key in (ord("l"),ord("L")):
                    marks[(f,mode)]=dict(frame=f,mode=mode,state=states[mode],scene=gate.scene_id,
                                         adaptive_anchor_drift_px=drift,mode_difference_px=separation)
                    print("Bad alignment:",marks[(f,mode)],flush=True)
                    paused=True;continue
                if key==32:paused=not paused
                if key in (ord("d"),ord("D")):paused=True;break
                if not paused:break
            f+=1
            if stop:break
    finally:
        cap.release();cv2.destroyAllWindows()
    summary={name:dict(c) for name,c in counts.items()}
    out=dict(video=str(Path(a.video).resolve()),frames=f,fps=fps,counts=summary,
             rejected_updates={name:t.rejected_updates for name,t in trackers.items()},
             refreshes=refreshes,marked_bad=list(marks.values()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix(a.output.suffix+".tmp")
    tmp.write_text(json.dumps(out,indent=2));tmp.replace(a.output)
    print("Reviewed:",f,"frames")
    print("States:",summary)
    print("Rejected:",out["rejected_updates"])
    print("Scene changes:",[(r["frame"],r["scene"]) for i,r in enumerate(refreshes) if i==0 or r["scene"]!=refreshes[i-1]["scene"]])
    print("Maximum adaptive anchor drift (px):",max((r["adaptive_anchor_drift_px"] for r in refreshes if r["adaptive_anchor_drift_px"] is not None),default=None))
    print("Bad alignment marks:",out["marked_bad"])
    print("Saved:",a.output)
    print("Visual experiment only; a fixed anchor can be wrong or stale if the camera moves. No production changes.")


if __name__=="__main__":main()
