"""V8.1 offline evidence experiment; frozen V8 comparison and shadow review flags.
No model training, production changes, or automatic ground/line decisions.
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


def measured(track,f):
    p=track.get(f)
    return p if p is not None and p.get("state")=="det" else None


def xy(p):
    return np.array([p["x"],p["y"]],float)


def smooth_rising_shadow(e,track,scale,fps):
    if e.get("source")!="shadow_convergence":return None
    f=e["frame"]
    pts=[measured(track,k) for k in range(f-3,f+4)]
    if any(p is None for p in pts) or len({p["seg"] for p in pts})!=1:return None
    z=np.array([xy(p) for p in pts])
    if math.dist(e["image_xy"],z[3])>8*scale:return None
    if any(p.get("t") is None for p in pts):return None
    t=np.array([p["t"] for p in pts]);t=(t-t[3])*fps
    if not np.isfinite(t).all() or np.any(np.diff(t)<.4) or np.any(np.diff(t)>2):return None
    if not np.all(np.diff(z[:,1])<0):return None
    coeff=np.polyfit(t,z,2)
    fit=t[:,None]**2*coeff[0]+t[:,None]*coeff[1]+coeff[2]
    rms=float(np.sqrt(np.mean(np.sum((fit-z)**2,axis=1))))
    # An ascending trajectory with a smooth positive image-y curvature is
    # compatible with free flight. Shadow alone cannot certify an impact.
    if coeff[0,1]>0 and rms<=1.5*scale:return dict(rms=round(rms,3))
    return None


def contradictory_sparse(e,track,scale):
    if e.get("source")!="sparse_measured_turn":return None
    fs=e.get("evidence_frames",[])
    if len(fs)!=4:return None
    f=e["frame"];a,b=measured(track,fs[1]),measured(track,f)
    if a is None or b is None or a["seg"]!=b["seg"]:return None
    if math.dist(e["image_xy"],xy(b))>5*scale:return None
    # Do not bridge across a real measured turn earlier in the same track.
    for k in range(fs[1],f):
        p=measured(track,k)
        if p is None or p["seg"]!=b["seg"]:continue
        if p["y"]>b["y"]+2*scale and abs(p["x"]-b["x"])<=max(10*scale,12*scale*(f-k)):
            return dict(conflicting_frame=k,dy=round(p["y"]-b["y"],2))
    return None


def weak_recovery(raw,track,spans,scale):
    """Use weak *observations* only when supported by a later measured track.
    Never edit the track, extrapolate a landing, or declare a floor contact.
    """
    found=[]
    for span in spans:
        lo,hi=span["start"],span["end"]
        for f in range(lo+1,hi-5):
            if measured(track,f) is not None:continue
            best=None
            for j in range(f+3,min(f+6,hi-1)+1):
                a,b=measured(track,j),measured(track,j+1)
                if a is None or b is None or a["seg"]!=b["seg"] or min(a["conf"],b["conf"])<.15:continue
                if any(measured(track,k) is not None for k in range(f,j)):continue
                for p in raw.get(f,[]):
                    if not .05<=p[2]<.15:continue
                    u=(xy(a)-np.array(p[:2]))/(j-f)
                    if not -20*scale<=u[1]<=-.8*scale or math.hypot(*u)>30*scale:continue
                    tail=xy(b)-xy(a)
                    if np.dot(u,tail)<=0 or abs(tail[0]-u[0])>max(8*scale,abs(u[0])*1.5):continue
                    for prev in raw.get(f-1,[]):
                        if prev[2]<.05:continue
                        v=np.array(p[:2])-np.array(prev[:2])
                        if v[1]<2*scale or np.linalg.norm(v)>35*scale:continue
                        if abs(v[0]-u[0])>max(4*scale,abs(u[0])):continue
                        if not .12<=-u[1]/v[1]<=2.0:continue
                        matched=[]
                        for k in range(f+1,j):
                            target=np.array(p[:2])+u*(k-f)
                            options=[r for r in raw.get(k,[]) if r[2]>=.05 and np.linalg.norm(np.array(r[:2])-target)<=6*scale]
                            if options:
                                q=min(options,key=lambda r:np.linalg.norm(np.array(r[:2])-target))
                                matched.append((k,q))
                        if len(matched)<max(2,j-f-2) or matched[0][0]!=f+1:continue
                        if matched[0][1][1]>p[1]+1*scale:continue
                        chain=[(f-1,prev),(f,p)]+matched+[(j,[a["x"],a["y"],a["conf"]]),(j+1,[b["x"],b["y"],b["conf"]])]
                        # Require coherent travel along x; reject static-object jumps.
                        sign=np.sign(u[0])
                        if abs(u[0])<1*scale or any((q[0]-r[0])*sign<-.5*scale for (_,r),(_,q) in zip(chain,chain[1:])):continue
                        score=len(matched)*.1+sum(q[2] for _,q in chain)/len(chain)
                        item=dict(frame=f,image_xy=p[:2],source="weak_anchored_turn",score=score,
                                  evidence_frames=[k for k,_ in chain],review_only=True)
                        if best is None or score>best["score"]:best=item
            if best is not None:found.append(best)
    return sparse.merge([],found,scale)


def rejected_recovery(events,track,spans,scale):
    recovered=[]
    for e in events:
        if e.get("type")!="bounce" or e.get("ground_contact")!="rejected" or e.get("source")!="side_vertical":continue
        if e.get("ground_evidence") not in ("airborne_near_player","separated_shadow"):continue
        f=e["frame"]
        if not any(s["start"]<=f-3 and f+3<=s["end"] for s in spans):continue
        pts=[measured(track,k) for k in range(f-3,f+4)]
        if any(p is None for p in pts) or len({p["seg"] for p in pts})!=1:continue
        z=np.array([xy(p) for p in pts])
        if math.dist(z[3],e["image_xy"])>8*scale:continue
        vin=(z[3]-z[0])/3;vout=(z[-1]-z[3])/3
        if vin[1]<2*scale or vout[1]>-2*scale:continue
        if not .25<=-vout[1]/vin[1]<=2.5 or abs(vin[0]-vout[0])>max(3*scale,abs(vin[1])*.65):continue
        if z[3,1]<max(z[:,1])-1*scale:continue
        recovered.append(dict(frame=f,image_xy=e["image_xy"],source="rejected_measured_turn",
                              original_evidence=e["ground_evidence"],score=1.,
                              evidence_frames=list(range(f-3,f+4)),review_only=True))
    return recovered


def volley_flag(e,poses,scale):
    """Reach proximity is a review flag, not proof of a paddle contact."""
    if e.get("image_xy") is None:return None
    for b,k,c in poses:
        if len(k)<17:continue
        v=pose.pose_evidence(e["image_xy"],b,k,c)
        if v["height"]<20*scale or v["box_distance"]>.15:continue
        if any(v[key] is None for key in ("wrist","arm","ankle")):continue
        if (v["wrist"]<=.20 and v["arm"]<=.10 and
            v["ankle"]>=.45 and v["foot_clearance"]>=.45):
            return {key:round(float(v[key]),3) for key in
                    ("wrist","arm","ankle","foot_clearance","box_distance")}
    return None


def smooth_shadow_v8(e,track,scale,fps):
    """Smooth monotonic 2D flight is weak evidence for a shadow-only impact."""
    if e.get("source")!="shadow_convergence" or e.get("image_xy") is None:return None
    f=e["frame"]
    pts=[measured(track,k) for k in range(f-3,f+4)]
    if any(p is None for p in pts) or len({p["seg"] for p in pts})!=1:return None
    if any(p.get("t") is None for p in pts):return None
    z=np.array([xy(p) for p in pts])
    if math.dist(e["image_xy"],z[3])>8*scale:return None
    t=np.array([p["t"] for p in pts]);t=(t-t[3])*fps
    if not np.isfinite(t).all() or np.any(np.diff(t)<.4) or np.any(np.diff(t)>2):return None
    dy=np.diff(z[:,1])
    if not (np.all(dy>0) or np.all(dy<0)):return None
    coeff=np.polyfit(t,z,2)
    fit=t[:,None]**2*coeff[0]+t[:,None]*coeff[1]+coeff[2]
    rms=float(np.sqrt(np.mean(np.sum((fit-z)**2,axis=1))))
    if rms<=1.5*scale:return dict(rms=round(rms,3),dy=np.round(dy,2).tolist())
    return None


def refine_impulses(events,track,spans,scale):
    """Recover local measured peaks near weak/rejected impulse proposals.

    The small upward turn and subsequent descent are only image-plane
    evidence. Never claim a confirmed ground point or use label positions.
    """
    found=[]
    for e in events:
        if e.get("type")!="bounce" or e.get("source")!="side_ground_impulse":continue
        if e.get("ground_contact") not in ("unconfirmed","rejected"):continue
        if e.get("ground_evidence") not in ("trajectory_only","airborne_near_player","separated_shadow"):continue
        f0=int(e["frame"]);best=None
        for f in range(f0-2,f0+3):
            if not any(s["start"]<=f-3 and f+4<=s["end"] for s in spans):continue
            pts=[measured(track,k) for k in range(f-3,f+5)]
            if any(p is None for p in pts) or len({p["seg"] for p in pts})!=1:continue
            if min(p["conf"] for p in pts)<.20:continue
            z=np.array([xy(p) for p in pts])
            if e.get("image_xy") is None or math.dist(e["image_xy"],z[3])>60*scale:continue
            if any(p.get("t") is None for p in pts):continue
            t=np.array([p["t"] for p in pts]);dt=np.diff(t)
            if not np.isfinite(dt).all() or np.any(dt<=0) or max(dt)>2*min(dt):continue
            vin=(z[3]-z[0])/3
            drop=z[3,1]-z[4,1]
            if vin[1]<1.5*scale or drop<.5*scale:continue
            if not np.all(np.diff(z[:4,1])>0):continue
            if drop>1.4*vin[1] or z[7,1]-min(z[4:,1])<1.5*scale:continue
            if abs(z[4,0]-z[3,0] - vin[0])>max(6*scale,abs(vin[0])*1.5):continue
            score=float(vin[1]- (z[5,1]-z[3,1])/2)
            item=dict(frame=f,image_xy=z[3].tolist(),source="refined_low_impulse",
                      original_frame=f0,original_evidence=e["ground_evidence"],
                      review_only=True,score=score,evidence_frames=list(range(f-3,f+5)))
            if best is None or score>best["score"]:best=item
        if best is not None:found.append(best)
    return sparse.merge([],found,scale)


def sparse_smooth_shadow(e,track,scale,fps,spans):
    """Flag shadow-only events on smooth measured flight across short gaps.

    Uses only measured observations and actual timestamps. A smooth fit
    is not proof of airborne motion; defer for review, never delete labels.
    """
    if e.get("source")!="shadow_convergence" or e.get("image_xy") is None:return None
    f=int(e["frame"])
    center=measured(track,f)
    if center is None or math.dist(e["image_xy"],xy(center))>8*scale:return None
    span=next((s for s in spans if s["start"]<=f<=s["end"]),None)
    if span is None:return None
    lo=max(span["start"],f-6);hi=min(span["end"],f+6)
    def same(k):
        p=measured(track,k)
        return p if p is not None and p.get("seg")==center.get("seg") else None
    before=[p for k in range(lo,f) if (p:=same(k)) is not None][-3:]
    after=[p for k in range(f+1,hi+1) if (p:=same(k)) is not None][:3]
    if len(before)!=3 or len(after)!=3:return None
    points=before+[center]+after
    fs=[int(p["f"]) for p in points]
    # Any explicit other segment inside the window is a discontinuity.
    if any(track.get(k) is not None and track[k].get("seg")!=center.get("seg")
           for k in range(fs[0],fs[-1]+1)):return None
    if max(np.diff(fs))>3:return None
    if any(p.get("t") is None for p in points):return None
    t=np.asarray([p["t"] for p in points],float)
    t=(t-t[3])*fps
    dt=np.diff(t)
    if not np.isfinite(t).all() or np.any(dt<.4) or np.any(dt>3.5):return None
    z=np.asarray([xy(p) for p in points],float)
    if not np.isfinite(z).all():return None
    # At the proposed contact require measured motion to keep its vertical
    # direction. A later apex is allowed, but not a local reversal.
    vin=(z[3]-z[2])/dt[2];vout=(z[4]-z[3])/dt[3]
    if vin[1]*vout[1]<=0 or min(abs(vin[1]),abs(vout[1]))<1.*scale:return None
    coeff=np.polyfit(t,z,2)
    fit=t[:,None]**2*coeff[0]+t[:,None]*coeff[1]+coeff[2]
    err=np.linalg.norm(fit-z,axis=1)
    rms=float(np.sqrt(np.mean(err**2)))
    if rms>1.5*scale or float(max(err))>2.5*scale:return None
    return dict(rms=round(rms,3),max_error=round(float(max(err)),3),
                measured_frames=fs,vy_in=round(float(vin[1]),2),vy_out=round(float(vout[1]),2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--reviews",required=True,nargs="+",type=Path)
    p.add_argument("--model",default=Path("yolo11s-pose.pt"),type=Path)
    p.add_argument("--device",default=None)
    p.add_argument("--gap-audit",action="store_true",help="Compare experimental gap-turn recovery and weak-exit flags after V8.1")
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
        recovered=sparse.merge(weak_recovery(raw,track,spans,scale),
                               rejected_recovery(run["events"],track,spans,scale),scale)
        refined=refine_impulses(run["events"],track,spans,scale)
        reviews.append(dict(lo=lo,hi=hi,review=r,base=base,turns=turns,extra=extra,
                            combined=combined,dup=dup,merged=merged,recovered=recovered,refined=refined,spans=spans))
        wanted.update(e["frame"] for e in merged+recovered+refined)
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
        show("V6 frozen",final)
        retained=[];deferred=[]
        for e in final:
            evidence=smooth_rising_shadow(e,track,scale,fps)
            reason="smooth_rising_shadow" if evidence is not None else None
            if reason is None:
                evidence=contradictory_sparse(e,track,scale)
                if evidence is not None:reason="contradictory_sparse"
            if reason:
                deferred.append(e)
                print("V7 additional review flag:",e["frame"],reason,evidence)
            else:retained.append(e)
        show("V7 retained (no recovery)",retained)
        recovered=[]
        for e in q["recovered"]:
            if any(abs(e["frame"]-b["frame"])<=3 and b.get("image_xy") is not None and
                   math.dist(e["image_xy"],b["image_xy"])<=15*scale for b in final):continue
            reason=v5_flag(e)
            if reason:
                print("Recovery deferred by floor check:",e["frame"],reason);continue
            flag,_=player_flag(e,pose_cache.get(e["frame"],[]),track,scale)
            if flag:
                print("Recovery deferred by player check:",e["frame"],flag);continue
            recovered.append(e)
            print("Recovery review-only:",e["frame"],e["source"],e["evidence_frames"])
        show("V7 recovery review-only",recovered)
        frozen=sparse.merge(retained,recovered,scale)
        show("V7 retained + recovery proposals (NOT confirmed)",frozen)
        volley_kept=[]
        for e in frozen:
            v=volley_flag(e,pose_cache.get(e["frame"],[]),scale)
            if v is not None:
                print("V8 volley review flag:",e["frame"],v)
            else:volley_kept.append(e)
        show("V8 volley only",volley_kept)
        kept=[]
        for e in volley_kept:
            detail=smooth_shadow_v8(e,track,scale,fps)
            corroborated=e.get("image_xy") is not None and any(
                abs(b["frame"]-e["frame"])<=3 and b.get("image_xy") is not None and
                math.dist(e["image_xy"],b["image_xy"])<=15*scale for b in support)
            if detail is not None and not corroborated:
                print("V8 shadow review flag:",e["frame"],detail)
            else:kept.append(e)
        show("V8 volley + shadow",kept)
        extra8=[]
        for e in q["refined"]:
            if any(abs(e["frame"]-b["frame"])<=3 and b.get("image_xy") is not None and
                   math.dist(e["image_xy"],b["image_xy"])<=15*scale for b in kept):continue
            if v5_flag(e):
                print("V8 recovery deferred by floor check:",e["frame"]);continue
            flag,_=player_flag(e,pose_cache.get(e["frame"],[]),track,scale)
            if flag or volley_flag(e,pose_cache.get(e["frame"],[]),scale):
                print("V8 recovery deferred by player check:",e["frame"]);continue
            extra8.append(e)
            print("V8 refined review-only:",e["frame"],"from",e["original_frame"],e["image_xy"])
        v8=sparse.merge(kept,extra8,scale)
        show("V8 combined proposals (NOT confirmed)",v8)
        v81=[];deferred81=[]
        for e in v8:
            info=sparse_smooth_shadow(e,track,scale,fps,q["spans"])
            corroborated=e.get("image_xy") is not None and any(
                b is not e and b.get("source")!="shadow_convergence" and
                abs(b["frame"]-e["frame"])<=3 and b.get("image_xy") is not None and
                math.dist(e["image_xy"],b["image_xy"])<=15*scale for b in support+v8)
            if info is not None and not corroborated:
                print("V8.1 sparse smooth shadow REVIEW ONLY:",e["frame"],info)
                deferred81.append(e)
            else:v81.append(e)
        print("V8.1 deferred shadow frames:",[e["frame"] for e in deferred81])
        show("V8.1 combined proposals (NOT confirmed)",v81)
        if a.gap_audit:
            gap=import_module("63_audit_gap_bounces")
            def close(e,b):
                return (abs(e["frame"]-b["frame"])<=3 and e.get("image_xy") is not None
                        and b.get("image_xy") is not None and math.dist(e["image_xy"],b["image_xy"])<=15*scale)
            additions=[e for e in gap.gap_turns(track,q["spans"],scale) if not any(close(e,b) for b in v81)]
            flags=[f for e in v81 if (f:=gap.weak_exit(e,track,scale)) is not None]
            removed={f["frame"] for f in flags}
            combined82=sorted([e for e in v81 if e["frame"] not in removed]+additions,key=lambda e:e["frame"])
            print("V8.2 gap additions:",additions)
            print("V8.2 weak exit flags:",flags)
            show("V8.2 add only (offline)",v81+additions)
            show("V8.2 experimental (offline, no new pose validation)",combined82)

    print("\nAggregate (development data, NOT independent validation)")
    for name,(tp,fp,fn) in totals.items():
        precision=100*tp/max(1,tp+fp);recall=100*tp/max(1,tp+fn)
        f1=200*tp/max(1,2*tp+fp+fn)
        print(f"{name}: TP={tp} FP={fp} FN={fn} P={precision:.1f}% R={recall:.1f}% F1={f1:.1f}%")
    print("Flagged events remain review-only; no ground confirmation or IN/OUT.")
    print("No ball inference, training, MP4 or production changes.")


if __name__=="__main__":main()
