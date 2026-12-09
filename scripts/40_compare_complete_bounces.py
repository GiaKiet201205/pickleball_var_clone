"""Compare complete offline bounce candidate stack and player-contact review flags.

No ball inference, training, line decisions, or production changes.
Review-only flags are not proof of a racket strike. Evaluate on supplied
reviewed intervals; unknown court/pose/motion evidence is retained.
"""
import argparse
import json
import math
from pathlib import Path
from importlib import import_module
import cv2
import numpy as np

filters=import_module("37_compare_bounce_filters")
low=import_module("38_compare_low_bounces")
pose=import_module("39_audit_player_contact")
sparse=low.sparse
short=low.short


def powered_motion(e,track,scale):
    f=int(e["frame"])
    before=[track.get(k) for k in range(f-2,f+1)]
    if any(p is None or p.get("state")!="det" for p in before):return None
    if math.dist(e["image_xy"],[before[-1]["x"],before[-1]["y"]])>10*scale:return None
    first=next((k for k in range(f+1,f+7)
                if track.get(k,{}).get("state")=="det"),None)
    if first is None or not 2<=first-f-1<=5:return None
    after=[track.get(k) for k in range(first,first+3)]
    if any(p is None or p.get("state")!="det" for p in after):return None
    points=before+after
    if len({p.get("seg") for p in points})!=1:return None
    if any(p.get("t") is None for p in points):return None
    t=np.array([p["t"] for p in points],float)
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0) or t[-1]-t[0]>.5:return None
    xy=np.array([[p["x"],p["y"]] for p in points],float)
    if not np.isfinite(xy).all():return None
    vin=(xy[2]-xy[0])/(t[2]-t[0])
    vout=(xy[5]-xy[3])/(t[5]-t[3])
    s1,s2=map(float,(np.linalg.norm(vin),np.linalg.norm(vout)))
    if s1<60*scale:return None
    ratio=s2/s1
    return dict(ratio=ratio,vin=vin.tolist(),vout=vout.tolist(),
                gap=first-f-1,strong=bool(vin[1]>60*scale and vout[1]<-60*scale and ratio>=1.6))


def player_flag(e,poses,track,scale):
    if e.get("image_xy") is None:return None,None
    motion=powered_motion(e,track,scale)
    for b,k,c in poses:
        if len(k)<17:continue
        v=pose.pose_evidence(e["image_xy"],b,k,c)
        if v["height"]<20*scale or v["box_distance"]>.65:continue
        if any(v[key] is None for key in ("wrist","arm","ankle")):continue
        if v["foot_clearance"]<.25 or v["ankle"]<.20:continue
        if v["wrist"]<=.10 and v["arm"]<=.05:return "hand_proximity",v
        if (motion and motion["strong"] and v["wrist"]<=.40
            and v["arm"]<=.38 and v["box_distance"]<=.25):
            return "possible_powered_stroke",dict(v,motion=motion)
    return None,motion


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--reviews",required=True,nargs="+",type=Path)
    p.add_argument("--model",default=Path("yolo11s-pose.pt"),type=Path)
    p.add_argument("--device",default=None)
    a=p.parse_args()
    if not a.model.is_file():raise SystemExit(f"Existing pose weights not found: {a.model}")
    report=json.loads(a.report.read_text())
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    video=Path(report["video"]).expanduser().resolve()
    w,h=int(meta["width"]),int(meta["height"]);scale=max(w,h)/1280.
    raw={int(p["frame"]):p["candidates"] for p in report["per_frame"]}
    track={int(p["f"]):p for p in run["ball"]}
    reviews=[];wanted=set()
    for path in a.reviews:
        r=json.loads(path.read_text())
        if not r.get("review_complete"):raise SystemExit(f"Incomplete: {path}")
        if (Path(r["video"]).expanduser().resolve()!=video or r["video_bytes"]!=video.stat().st_size
            or (r["width"],r["height"])!=(w,h)):raise SystemExit(f"Source mismatch: {path}")
        lo,hi=r["review_start"],r["review_end"]
        if any(lo<=q["hi"] and hi>=q["lo"] for q in reviews):raise SystemExit("Review ranges overlap")
        if not all(f in raw for f in range(lo,hi+1)):raise SystemExit("Incomplete raw cache")
        spans=meta.get("analysis_spans") or [dict(start=lo,end=hi)]
        spans=[dict(start=max(lo,int(s["start"])),end=min(hi,int(s["end"])))
               for s in spans if int(s["end"])>=lo and int(s["start"])<=hi]
        base=[e for e in run["events"] if e["type"]=="bounce" and lo<=e["frame"]<=hi
              and e.get("ground_contact") in ("estimated","confirmed")]
        turns=short.proposals(raw,spans,.15,1.5*scale,45*scale)
        initial=sparse.merge(base,turns,scale)
        extra=sparse.sparse_proposals(raw,spans,8,scale)
        combined=sparse.merge(initial,extra,scale)
        dup={id(e) for e in extra if any(e is q for q in combined)
             and filters.duplicate_sparse(e,initial,raw,scale) is not None}
        low_events=low.low_proposals(track,spans,scale,min_drop=.65)
        merged=sparse.merge(combined,low_events,scale)
        reviews.append(dict(lo=lo,hi=hi,review=r,base=base,turns=turns,extra=extra,
                            combined=combined,dup=dup,merged=merged))
        wanted.update(e["frame"] for e in merged)
    if not wanted:raise SystemExit("No proposals")
    if len(wanted)>120:raise SystemExit("Use shorter reviews (max 120 proposal frames)")
    from ultralytics import YOLO
    model=YOLO(str(a.model.resolve()))
    if model.task!="pose":raise SystemExit("Expected pose weights")
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit("Cannot open video")
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.
    primary=filters.PrimaryViewGate(fps,"side")
    near=filters.NearCourtTracker(fps,view="side",stabilize=True)
    near.interval=primary.interval
    snapshots={};pose_cache={}
    print(f"Sequential geometry replay; pose on {len(wanted)} candidate frames.",flush=True)
    try:
        for f in range(max(wanted)+1):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            if image.shape[:2]!=(h,w):raise RuntimeError("Dimensions changed")
            accepted=primary.update(f,image)
            if primary.changed:near.reset_geometry()
            if not accepted:near.current=None;projection=None
            elif primary.last_check==f:projection,_=near.update(f,image,detected=primary.detected)
            else:projection,_=near.update(f,image)
            near.history.clear()
            if f not in wanted:continue
            snapshots[f]=projection
            kwargs=dict(imgsz=960,conf=.5,verbose=False)
            if a.device is not None:kwargs["device"]=a.device
            result=model.predict(image,**kwargs)[0]
            if result.keypoints is None or result.boxes is None or result.keypoints.conf is None:
                pose_cache[f]=[]
            else:
                pose_cache[f]=list(zip(result.boxes.xyxy.cpu().numpy(),
                    result.keypoints.xy.cpu().numpy(),result.keypoints.conf.cpu().numpy()))
            print(f"  Pose frame {f}",flush=True)
    finally:cap.release()
    totals={}
    for q in reviews:
        r=q["review"];marks=[e for e in r["events"] if e["kind"]=="bounce"]
        uncertain=[e["frame"] for e in r["events"] if e["kind"]=="uncertain"]
        print(f"\nReview {q['lo']}-{q['hi']}")
        def show(name,events):
            m,fp,ignored=short.evaluate(events,marks,uncertain,3,15*scale)
            used={id(e) for e,d in m.values()}
            tp=len(m);fn=len(marks)-tp
            print(f"{name}: total={len(events)} TP={tp} FP={fp} FN={fn} ignored={ignored}")
            print("  missed:",[e["frame"] for j,e in enumerate(marks) if j not in m])
            print("  unmatched:",[e["frame"] for e in events if id(e) not in used and not any(abs(e["frame"]-u)<=3 for u in uncertain)])
            acc=totals.setdefault(name,[0,0,0])
            for i,v in enumerate((tp,fp,fn)):acc[i]+=v
        support=q["turns"]+q["extra"]+[e for e in q["base"] if e.get("source")!="shadow_convergence"]
        def v5_flag(e):
            if id(e) in q["dup"]:return "duplicate_sparse"
            xy=e.get("image_xy")
            if xy is not None:
                d=filters.floor_limit(snapshots.get(e["frame"]),xy,5.,scale)
                if d is not None and d< -12*scale:return "above_floor_limit"
            if e.get("source")=="shadow_convergence":
                status,_=filters.shadow_motion_check(e,track,scale,fps)
                corroborated=xy is not None and any(abs(b["frame"]-e["frame"])<=3
                    and b.get("image_xy") is not None and math.dist(xy,b["image_xy"])<=15*scale for b in support)
                if status=="weak_shadow" and not corroborated:return "weak_shadow"
            return None
        v5=[e for e in q["combined"] if not v5_flag(e)]
        with_low=[e for e in q["merged"] if not v5_flag(e)]
        hand=[];final=[]
        show("V5",v5)
        show("V5 + Low",with_low)
        print("Existing filter flags:",[(e["frame"],v5_flag(e)) for e in q["merged"] if v5_flag(e)])
        for e in with_low:
            flag,detail=player_flag(e,pose_cache.get(e["frame"],[]),track,scale)
            if flag:
                print("Player review flag:",e["frame"],flag,
                      {k:round(float(detail[k]),3) for k in ("wrist","arm","ankle","foot_clearance")})
                if flag=="possible_powered_stroke":print("  motion:",detail["motion"])
            if flag!="hand_proximity":hand.append(e)
            if flag is None:final.append(e)
        show("V5 + Low + Hand",hand)
        show("V5 + Low + Player",final)
    print("\nAggregate (development data, NOT independent validation)")
    for name,(tp,fp,fn) in totals.items():
        precision=100*tp/max(1,tp+fp);recall=100*tp/max(1,tp+fn)
        f1=200*tp/max(1,2*tp+fp+fn)
        print(f"{name}: TP={tp} FP={fp} FN={fn} P={precision:.1f}% R={recall:.1f}% F1={f1:.1f}%")
    print("Flagged events remain review-only; no ground confirmation or IN/OUT.")
    print("No ball inference, training, MP4 or production changes.")


if __name__=="__main__":main()
