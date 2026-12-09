"""Test conservative ground-region veto and sparse duplicate suppression.

Court geometry is replayed without YOLO; only the reviewed interval is scored.
A broad far floor limit is a review heuristic, not an IN/OUT boundary or proof
of contact. Unknown geometry is retained. No production changes.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from importlib import import_module
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.primary_view import PrimaryViewGate
from pickvar.near_court import NearCourtTracker
from pickvar.court import CourtHomography,COURT_L,COURT_W

sparse=import_module("35_compare_sparse_bounces")
short=sparse.short


def floor_limit(snapshot,xy,runoff,scale):
    if snapshot is None or snapshot.get("orientation")!="baseline":return None
    if snapshot.get("geometry_held") and not snapshot.get("paint_rechecked"):return None
    H=CourtHomography(snapshot["H"])
    # Compare against an extended far baseline, NOT the actual boundary.
    # Require a sensible perspective projection before applying a veto.
    pts=np.asarray(H.court_to_image([[0,0],[COURT_W,0],[0,COURT_L],[COURT_W,COURT_L],
                                     [0,COURT_L+runoff],[COURT_W,COURT_L+runoff]]),float)
    if pts.shape!=(6,2) or not np.isfinite(pts).all():return None
    near,far,edge=pts[:2],pts[2:4],pts[4:]
    if not (near[:,1].mean()>far[:,1].mean()>edge[:,1].mean()
            and near[1,0]-near[0,0]>far[1,0]-far[0,0]>edge[1,0]-edge[0,0]>5*scale):
        return None
    dx=edge[1,0]-edge[0,0]
    if abs(edge[1,1]-edge[0,1])>dx*.3:return None
    # Avoid extrapolating this local geometry to the sides of the image.
    x,y=xy
    if not far[0,0]-30*scale<=x<=far[1,0]+30*scale:return None
    edge_y=edge[0,1]+(x-edge[0,0])*(edge[1,1]-edge[0,1])/dx
    return float(y-edge_y)


def duplicate_sparse(e,base,raw,scale):
    # An incoming leg spanning an existing impact and a later sparse turn can
    # reuse that same impact. Require a compatible measured point at the
    # earlier impact, and a short, plausible displacement to the new point.
    fs=e.get("evidence_frames",[])
    if len(fs)!=4:return None
    for b in base:
        f=b["frame"];dt=e["frame"]-f
        if not 1<=dt<=3 or not fs[1]<f<fs[2]:continue
        xy=b.get("image_xy")
        if xy is None:continue
        if not any(p[2]>=.05 and math.dist(p[:2],xy)<=8*scale for p in raw.get(f,[])):continue
        if math.dist(xy,e["image_xy"])<=min(45*scale,15*scale*dt):
            return b
    return None


def shadow_motion_check(event,track,scale,fps):
    """A smooth measured flight weakens shadow-only contact evidence.

    This is a conservative review flag, not a proof of airborne motion.
    Missing measurements, mixed track segments, or inconsistent timing are
    unknown; never substitute interpolated points for measurements.
    """
    f=event["frame"]
    samples=[track.get(k) for k in range(f-1,f+4)]
    if any(p is None or p.get("state")!="det" for p in samples):return "unknown",{}
    if len({p.get("seg") for p in samples})!=1:return "unknown",{}
    if event.get("image_xy") is None or math.dist(event["image_xy"],[samples[1]["x"],samples[1]["y"]])>8*scale:
        return "unknown",{}
    xy=np.asarray([[p["x"],p["y"]] for p in samples],float)
    if all(p.get("t") is not None for p in samples):
        dt=np.diff([p["t"] for p in samples])*fps
        if not np.all(np.isfinite(dt)) or np.any(dt<.4) or np.any(dt>2.):return "unknown",{}
    else:
        dt=np.ones(4)
    v=np.diff(xy,axis=0)/dt[:,None]
    if not np.isfinite(v).all():return "unknown",{}
    vin,vout=v[:2]
    speed=float(max(np.linalg.norm(vin),np.linalg.norm(vout)))
    if speed<2*scale:return "unknown",{}
    impulse=float(np.linalg.norm(vout-vin))
    tail=float(np.linalg.norm(np.mean(v[2:],axis=0)-vout))
    smooth=(impulse<=max(1.5*scale,.20*speed)
            and tail<=max(2.5*scale,.35*speed)
            and float(np.dot(vin,vout))>0)
    return ("weak_shadow" if smooth else "not_flagged"),dict(
        vin=np.round(vin,2).tolist(),vout=np.round(vout,2).tolist(),
        impulse=round(impulse,2),tail_change=round(tail,2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--review",type=Path,required=True)
    a=p.parse_args()
    report=json.loads(a.report.read_text());review=json.loads(a.review.read_text())
    video=Path(report["video"]).expanduser().resolve()
    if not review.get("review_complete"):raise SystemExit("Complete review first")
    if video!=Path(review["video"]).expanduser().resolve() or video.stat().st_size!=review["video_bytes"]:raise SystemExit("Video differs")
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    w,h=int(meta["width"]),int(meta["height"])
    if (w,h)!=(review["width"],review["height"]):raise SystemExit("Dimensions differ")
    lo,hi=review["review_start"],review["review_end"]
    raw={int(p["frame"]):p["candidates"] for p in report["per_frame"]}
    if not all(f in raw for f in range(lo,hi+1)):raise SystemExit("Incomplete candidate cache")
    spans=meta.get("analysis_spans") or [dict(start=lo,end=hi)]
    spans=[dict(start=max(lo,int(s["start"])),end=min(hi,int(s["end"]))) for s in spans
           if int(s["end"])>=lo and int(s["start"])<=hi]
    scale=max(w,h)/1280.
    marks=[e for e in review["events"] if e["kind"]=="bounce"]
    uncertain=[e["frame"] for e in review["events"] if e["kind"]=="uncertain"]
    base=[e for e in run["events"] if e["type"]=="bounce" and lo<=e["frame"]<=hi
          and e.get("ground_contact") in ("confirmed","estimated")]
    turns=short.proposals(raw,spans,.15,1.5*scale,45*scale)
    initial=sparse.merge(base,turns,scale)
    extra=sparse.sparse_proposals(raw,spans,8,scale)
    combined=sparse.merge(initial,extra,scale)
    duplicates=[]
    for e in extra:
        if not any(e is q for q in combined):continue
        b=duplicate_sparse(e,initial,raw,scale)
        if b is not None:duplicates.append((e,b))
    without_dup=[e for e in combined if not any(e is q for q,b in duplicates)]
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit("Cannot open video")
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.
    primary=PrimaryViewGate(fps,"side")
    near=NearCourtTracker(fps,view="side",stabilize=True)
    near.interval=primary.interval
    snapshots={};wanted={e["frame"] for e in combined}
    try:
        for f in range(hi+1):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            accepted=primary.update(f,image)
            if primary.changed:near.reset_geometry()
            if not accepted:near.current=None;projection=None
            elif primary.last_check==f:projection,_=near.update(f,image,detected=primary.detected)
            else:projection,_=near.update(f,image)
            if f in wanted:snapshots[f]=projection
            near.history.clear()
    finally:cap.release()
    def show(name,events):
        matched,fp,ignored=short.evaluate(events,marks,uncertain,3,15*scale)
        print(f"{name}: total={len(events)} TP={len(matched)} FP={fp} FN={len(marks)-len(matched)} ignored={ignored}")
        used={id(e) for e,d in matched.values()}
        print("  missed:",[e["frame"] for j,e in enumerate(marks) if j not in matched])
        print("  unmatched:",[e["frame"] for e in events if id(e) not in used and not any(abs(e["frame"]-u)<=3 for u in uncertain)])
    show("Combined baseline",combined)
    print("Possible repeated impact:",[(e["frame"],b["frame"]) for e,b in duplicates])
    show("Duplicate suppression only",without_dup)
    for runoff in (3.,5.):
        distances={}
        for e in combined:
            xy=e.get("image_xy")
            distances[id(e)]=floor_limit(snapshots.get(e["frame"]),xy,runoff,scale) if xy is not None else None
        print(f"\\nFar floor extension={runoff:g}m; signed image distance (px; negative above limit)")
        print([(e["frame"],round(distances[id(e)],1) if distances[id(e)] is not None else "unknown") for e in combined])
        def keep(e):
            d=distances[id(e)]
            return d is None or d>=-12*scale
        print("Vetoed:",[e["frame"] for e in combined if not keep(e)])
        show("Floor veto only",[e for e in combined if keep(e)])
        show("Floor veto + duplicate suppression",[e for e in without_dup if keep(e)])
    # Last runoff variant is 5m. Compare a weak-shadow review flag in addition
    # to the existing filters, without modifying the saved event report.
    track={int(p["f"]):p for p in run["ball"]}
    verified=[e for e in without_dup if keep(e)]
    support=turns+extra+[e for e in base if e.get("source")!="shadow_convergence"]
    shadow_events=[e for e in run["events"] if e.get("type")=="bounce"
                   and e.get("source")=="shadow_convergence"
                   and e.get("ground_contact") in ("estimated","confirmed")]
    statuses={};print("\nShadow-only motion check (5 consecutive measured points):")
    for e in shadow_events:
        status,info=shadow_motion_check(e,track,scale,fps)
        xy=e.get("image_xy")
        corroborated=xy is not None and any(abs(q["frame"]-e["frame"])<=3
            and q.get("image_xy") is not None and math.dist(xy,q["image_xy"])<=15*scale for q in support)
        if status=="weak_shadow" and corroborated:status="corroborated"
        statuses[id(e)]=status
        if lo<=e["frame"]<=hi:print(" ",e["frame"],status,info)
    from collections import Counter
    print("Full report shadow flags (unreviewed, NOT accuracy):",dict(Counter(statuses.values())))
    flagged=[e for e in verified if statuses.get(id(e))=="weak_shadow"]
    print("Moved to review-only:",[e["frame"] for e in flagged])
    show("Floor5m + duplicate + shadow review flag",[e for e in verified if statuses.get(id(e))!="weak_shadow"])
    print("Unknown geometry retained. Tuning interval only; floor extent is hypothetical, not measured.")
    print("No YOLO inference, training, video export or production changes.")


if __name__=="__main__":main()
