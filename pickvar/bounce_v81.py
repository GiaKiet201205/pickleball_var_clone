"""Experimental batch bounce candidate engine, frozen from V8.1 development.
No manual labels are used. All outputs are review-only, not ground proof.
"""
import math
import cv2
import numpy as np
from .court import CourtHomography, COURT_L, COURT_W

def proposals(raw, spans, conf, min_vy, max_step):
    result=[]
    for span in spans:
        start,end=int(span["start"]),int(span["end"])
        # Only consecutive actual detections. Reject paths that could jump
        # between a stationary distractor and the moving ball.
        for f in range(start+1,end):
            left=[p for p in raw.get(f-1,[]) if p[2]>=conf]
            center=[p for p in raw.get(f,[]) if p[2]>=conf]
            right=[p for p in raw.get(f+1,[]) if p[2]>=conf]
            for b in center:
                best=None
                for a in left:
                    vx,vy=b[0]-a[0],b[1]-a[1]
                    if vy<min_vy or math.hypot(vx,vy)>max_step:continue
                    for c in right:
                        ux,uy=c[0]-b[0],c[1]-b[1]
                        if uy>-min_vy or math.hypot(ux,uy)>max_step:continue
                        if not .25<=-uy/vy<=2.5:continue
                        if abs(ux-vx)>max(3.,.65*(abs(vx)+abs(ux)+abs(vy)+abs(uy))):continue
                        score=(a[2]+b[2]+c[2])/3-.02*abs(ux-vx)
                        item=dict(frame=f,image_xy=b[:2],score=score,
                                  conf=[round(p[2],3) for p in (a,b,c)],
                                  vy=[round(vy,2),round(uy,2)])
                        if best is None or score>best["score"]:best=item
                if best is not None:result.append(best)
    # Suppress local duplicates, not unrelated simultaneous image objects.
    kept=[]
    for p in sorted(result,key=lambda p:p["score"],reverse=True):
        if not any(abs(p["frame"]-q["frame"])<=2 and
                   math.dist(p["image_xy"],q["image_xy"])<=max_step*.5 for q in kept):
            kept.append(p)
    return sorted(kept,key=lambda p:p["frame"])


def sparse_proposals(raw,spans,max_gap,scale,conf=.15):
    found=[]
    for span in spans:
        lo,hi=span["start"],span["end"]
        def points(f):
            return [p for p in raw.get(f,[]) if p[2]>=conf]
        for f in range(lo+3,hi):
            for b in points(f):
                best=None
                for c in points(f+1):
                    ux,uy=c[0]-b[0],c[1]-b[1]
                    if not -45*scale<=uy<=-1.5*scale or math.hypot(ux,uy)>45*scale:continue
                    for gap in range(2,min(max_gap,f-lo-1)+1):
                        for a in points(f-gap):
                            vx,vy=(b[0]-a[0])/gap,(b[1]-a[1])/gap
                            if vy<1.5*scale or math.hypot(vx,vy)>45*scale:continue
                            if not .25<=-uy/vy<=2.5:continue
                            if abs(ux-vx)>max(3*scale,.65*(abs(vx)+abs(ux)+abs(vy)+abs(uy))):continue
                            for prev in points(f-gap-1):
                                wx,wy=a[0]-prev[0],a[1]-prev[1]
                                if wy<1.*scale or math.hypot(wx,wy)>45*scale:continue
                                # Broad acceleration allowance, but require a
                                # coherent incoming direction, not a static
                                # proposal joined to a distant moving object.
                                if abs(wx-vx)>max(3*scale,abs(vx)*.65+gap*.2*scale):continue
                                if abs(wy-vy)>max(2.5*scale,abs(vy)*.65+gap*.2*scale):continue
                                score=sum(p[2] for p in (prev,a,b,c))/4-.008*gap-.015*abs(ux-vx)
                                item=dict(frame=f,image_xy=b[:2],score=score,
                                          source="sparse_measured_turn",
                                          evidence_frames=[f-gap-1,f-gap,f,f+1],
                                          missing_interval=gap-1,
                                          vy=[round(wy,2),round(vy,2),round(uy,2)])
                                if best is None or score>best["score"]:best=item
                if best is not None:found.append(best)
    return merge([],found,scale)


def merge(base,extra,scale):
    kept=list(base)
    for e in sorted(extra,key=lambda p:p.get("score",0),reverse=True):
        if any(abs(e["frame"]-q["frame"])<=3 and
               e.get("image_xy") is not None and q.get("image_xy") is not None and
               math.dist(e["image_xy"],q["image_xy"])<=15*scale for q in kept):
            continue
        kept.append(e)
    return sorted(kept,key=lambda p:p["frame"])


def low_proposals(track,spans,scale,min_conf=.30,min_drop=.65,min_recovery=.30):
    found=[]
    for span in spans:
        lo,hi=span["start"],span["end"]
        for f in range(lo+3,hi-5):
            frames=list(range(f-3,f+7))
            pts=[track.get(k) for k in frames]
            if any(p is None or p.get("state")!="det" or p.get("conf",0)<min_conf for p in pts):
                continue
            if len({p.get("seg") for p in pts})!=1:continue
            xy=np.asarray([[p["x"],p["y"]] for p in pts],float)
            if not np.isfinite(xy).all():continue
            dx=np.diff(xy[:,0]);direction=np.sign(xy[-1,0]-xy[0,0])
            if not direction:continue
            travel=dx*direction
            if np.min(travel)<-.3*scale or np.max(travel)>12*scale:continue
            d=[float(np.sum(travel[i:i+3])) for i in (0,3,6)]
            if min(d)<2.4*scale or max(d)>2.5*min(d):continue
            # The three sections are measured directly, with no filled gaps.
            a,b,c=[float((xy[i+3,1]-xy[i,1])/d[j]) for j,i in enumerate((0,3,6))]
            drop=a-b;recovery=c-b
            if a<.35 or b>.55*a or drop<min_drop or recovery<min_recovery:continue
            if abs(b)>2.5 or abs(a)>4.0 or abs(c)>4.0:continue
            # Require an abrupt change across the centre, not just gradual
            # curvature across nine frames. Small image-y changes are allowed.
            local_in=(xy[3,1]-xy[2,1])/max(.4*scale,travel[2])
            local_out=(xy[4,1]-xy[3,1])/max(.4*scale,travel[3])
            local_drop=float(local_in-local_out)
            if local_drop<.25:continue
            found.append(dict(frame=f,image_xy=xy[3].tolist(),
                source="low_measured_impulse",score=drop+.35*recovery+.15*local_drop,
                slopes=[round(a,3),round(b,3),round(c,3)],
                local_drop=round(local_drop,3),evidence_frames=frames))
    kept=[]
    for e in sorted(found,key=lambda p:p["score"],reverse=True):
        if not any(abs(e["frame"]-q["frame"])<=4 and
                   math.dist(e["image_xy"],q["image_xy"])<=20*scale for q in kept):
            kept.append(e)
    return sorted(kept,key=lambda p:p["frame"])


def distance_to_segment(p,a,b):
    d=b-a
    t=float(np.dot(p-a,d)/max(np.dot(d,d),1e-9))
    return float(np.linalg.norm(p-a-np.clip(t,0,1)*d))


def pose_evidence(point,box,kpts,conf):
    p=np.asarray(point,float)
    x1,y1,x2,y2=map(float,box)
    h=max(1.,y2-y1)
    valid=lambda i: conf[i]>=.35 and np.isfinite(kpts[i]).all() and np.any(kpts[i])
    wrists=[float(np.linalg.norm(p-kpts[i]))/h for i in (9,10) if valid(i)]
    ankles=[float(np.linalg.norm(p-kpts[i]))/h for i in (15,16) if valid(i)]
    arms=[]
    for elbow,wrist in ((7,9),(8,10)):
        if valid(elbow) and valid(wrist):
            a,b=kpts[elbow],kpts[wrist]
            # Extended forearm is only a proxy for possible paddle reach.
            if np.linalg.norm(b-a)>=.03*h:
                arms.append(distance_to_segment(p,a,b+.75*(b-a))/h)
    return dict(height=round(h,1),
                box=[round(float(v),1) for v in box],
                wrist=min(wrists,default=None),arm=min(arms,default=None),
                ankle=min(ankles,default=None),
                foot_clearance=(y2-p[1])/h,
                box_distance=math.hypot(max(x1-p[0],0,p[0]-x2),max(y1-p[1],0,p[1]-y2))/h)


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
        v=pose_evidence(e["image_xy"],b,k,c)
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
    return merge([],found,scale)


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
        v=pose_evidence(e["image_xy"],b,k,c)
        if v["height"]<20*scale or v["box_distance"]>.15:continue
        if any(v[key] is None for key in ("wrist","arm","ankle")):continue
        if (v["wrist"]<=.20 and v["arm"]<=.10 and
            v["ankle"]>=.45 and v["foot_clearance"]>=.45):
            return {key:round(float(v[key]),3) for key in
                    ("wrist","arm","ankle","foot_clearance","box_distance")}
    return None


def final_paddle_flag(event, poses, events, scale, fps):
    """Reject likely low racket contacts before publishing a bounce.

    Scale distances to each player's height. A player's box alone, or a
    nearby foot, is NOT evidence of racket contact. Keep the old high-volley
    checks; this additional guard handles bent-over players at the kitchen.
    """
    point=event.get("image_xy")
    if point is None:return None
    frame=int(event["frame"])
    observed_hit=any(q.get("type")=="hit" and q.get("source") not in (None,"trajectory_inference")
                     and q.get("image_xy") is not None and q.get("frame") is not None
                     and abs(float(q["frame"])-frame)<=max(1,round(.08*fps))
                     and math.dist(q["image_xy"],point)<=22*scale for q in events)
    for box,kpts,conf in poses:
        if len(kpts)<17 or len(conf)<17:continue
        v=pose_evidence(point,box,kpts,conf)
        if v["height"]<20*scale or v["box_distance"]>.22:continue
        if v["wrist"] is None or v["arm"] is None:continue
        # Actual wrist/forearm support, not a blanket player-box exclusion.
        if v["wrist"]>.26 or v["arm"]>.085:continue
        ankle=v["ankle"]
        above_feet=v["foot_clearance"]>=.12
        away_from_feet=ankle is not None and ankle>=.20
        if observed_hit and (away_from_feet or above_feet):
            return "near_observed_racket_contact"
        if (above_feet and away_from_feet and
                (v["wrist"]<=.12 or v["arm"]<=.045)):
            return "low_racket_proximity"
    return None


def stroke_reversal(event, poses, track, scale, fps):
    """A lateral reversal near an extended arm is unlikely to be a floor bounce."""
    point = event.get('image_xy')
    if point is None or not poses:
        return None
    f = int(event['frame'])
    radius = max(2, round(.09*fps))
    legs = []
    for sign in (-1,1):
        samples = [track.get(f+sign*i) for i in range(1,radius+1)]
        samples = [p for p in samples if p and p.get('state')=='det']
        if len(samples)<2:
            return None
        legs.extend([samples[0],samples[-1]])
    if len({(p.get('seg'),p.get('scene'),p.get('geometry_epoch')) for p in legs}) != 1:
        return None
    a,b,c,d = [np.array([p['x'],p['y']],float) for p in legs]
    if max(math.dist(a,point), math.dist(c,point)) > 36*scale:
        return None
    incoming,outgoing = a-b,d-c
    if incoming[0]*outgoing[0]>=0 or min(abs(incoming[0]),abs(outgoing[0]))<4*scale:
        return None
    for box,kpts,conf in poses:
        if min(len(kpts),len(conf))<17:
            continue
        v = pose_evidence(point,box,kpts,conf)
        if (v['height']>=20*scale and v['foot_clearance']>.09 and
                v['wrist'] is not None and v['wrist']<.34 and
                v['arm'] is not None and v['arm']<.18 and
                v['ankle'] is not None and v['ankle']>.16):
            return 'stroke_direction_reversal'
    return None


def temporal_paddle_flag(event, pose_cache, events, scale, fps):
    """Check the contact location across a brief pose dropout.

    Both sides must independently place this location near a wrist/forearm
    and above the feet. Do not follow the ball to a later, separate stroke.
    """
    frame=int(event['frame'])
    reason=final_paddle_flag(event,pose_cache.get(frame,[]),events,scale,fps)
    if reason:return reason
    radius=max(1,round(.033*fps))
    def supported(frames):
        return any(final_paddle_flag(event,pose_cache.get(f,[]),events,scale,fps)
                   for f in frames)
    if (supported(range(frame-radius,frame)) and
            supported(range(frame+1,frame+radius+1))):
        return 'temporal_racket_proximity'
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
    return merge([],found,scale)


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



def _review_event(e,spans,fps,status,reason=None):
    f=int(e["frame"])
    span=next((s for s in spans if s["start"]<=f<=s["end"]),None)
    exact=float(e.get("frame_exact",f))
    t=float(e.get("t",exact/fps))
    out=dict(type="bounce",frame=f,frame_exact=exact,t=t,
             image_xy=[float(v) for v in e["image_xy"]] if e.get("image_xy") is not None else None,
             source=e.get("source","short_turn"),confidence="low",
             ground_contact="unconfirmed",ground_evidence="experimental_v81",
             needs_review=True,review_only=True,verdict="UNKNOWN",
             line_call_status="review_only",line_call_reason="experimental_v81",
             bounce_version="8.1",proposal_status=status)
    if span is not None:out["scene_id"]=span.get("scene_id",0)
    if reason:out["review_reason"]=reason
    if e.get("ground_evidence"):out["original_ground_evidence"]=e["ground_evidence"]
    if e.get("ground_contact"):out["original_ground_contact"]=e["ground_contact"]
    for key in ("original_frame","evidence_frames","original_evidence","measured_fit",
                "occluded","occluded_partial","contact_interval_frames","missing_interval","support_tier","occlusion_review",
                "court_context_verified","marker_only","impact_speed_ratio","fit_residual_px",
                "shared_acceleration_reference","short_exit_estimate"):
        if key in e:out[key]=e[key]
    return out


def analyze_candidates(video,events,ball,raw,spans,snapshots,fps,width,height,pose_model,device=None,check=None,gap_experimental=False,timed_gap_experimental=False,weak_support_floor=None,weak_anchor_conf=.10,occluded_gap_experimental=False,rally_recovery=False):
    """Run exact-frame pose for candidate frames and preserve deferred items separately."""
    check=check or (lambda:None)
    scale=max(width,height)/1280.
    track={int(p["f"]):p for p in ball}
    base=[e for e in events if e.get("type")=="bounce" and e.get("ground_contact") in ("estimated","confirmed")
          and any(s["start"]<=e["frame"]<=s["end"] for s in spans)]
    turns=proposals(raw,spans,.15,1.5*scale,45*scale)
    initial=merge(base,turns,scale)
    extra=sparse_proposals(raw,spans,8,scale)
    combined=merge(initial,extra,scale)
    dup={id(e) for e in extra if any(e is q for q in combined)
         and duplicate_sparse(e,initial,raw,scale) is not None}
    merged=merge(combined,low_proposals(track,spans,scale,min_drop=.65),scale)
    rally_candidates=[]
    if rally_recovery:
        from .rally_bounce import measured_floor_proposals
        rally_candidates=measured_floor_proposals(track,spans,fps,scale,weak_floor=weak_support_floor,anchor_conf=weak_anchor_conf,snapshots=snapshots)
        merged=merge(merged,rally_candidates,scale)
    recovered=merge(weak_recovery(raw,track,spans,scale),rejected_recovery(events,track,spans,scale),scale)
    refined=refine_impulses(events,track,spans,scale)
    gap_candidates=[];timed_candidates=[]
    if gap_experimental:
        from .bounce_gap import gap_turns,weak_exit
        gap_candidates=gap_turns(track,spans,scale)
        if timed_gap_experimental:
            from .bounce_gap import timed_gap_turns
            timed_candidates=timed_gap_turns(track,spans,fps,scale,weak_floor=weak_support_floor,anchor_conf=weak_anchor_conf)
    occluded_candidates=[]
    if gap_experimental and occluded_gap_experimental:
        from .occluded_bounce import occluded_gap_turns, partial_occluded_turns, curved_occluded_turns
        occluded_candidates=occluded_gap_turns(track,spans,fps,scale,weak_floor=weak_support_floor,anchor_conf=weak_anchor_conf)
        occluded_candidates+=curved_occluded_turns(track,spans,fps,scale,weak_floor=weak_support_floor,anchor_conf=weak_anchor_conf)
        occluded_candidates+=partial_occluded_turns(track,spans,fps,scale,weak_floor=weak_support_floor,anchor_conf=weak_anchor_conf)
    wanted={int(e["frame"]) for e in merged+recovered+refined+gap_candidates+timed_candidates+occluded_candidates}
    # Never borrow pose across an analysis span/scene boundary.
    radius=max(1,round(.033*fps))
    wanted.update(k for f in list(wanted) for s in spans if s['start']<=f<=s['end']
                  for k in range(max(s['start'],f-radius),min(s['end'],f+radius)+1))
    pose_cache={}
    if wanted:
        if pose_model is None:raise RuntimeError("V8.1 requires existing pose weights")
        cap=cv2.VideoCapture(str(video))
        if not cap.isOpened():raise RuntimeError("Cannot decode V8.1 pose frames")
        try:
            for f in range(max(wanted)+1):
                check()
                ok,image=cap.read()
                if not ok:raise RuntimeError(f"Cannot decode candidate frame {f}")
                if f not in wanted:continue
                if image.shape[:2]!=(height,width):raise RuntimeError("Candidate frame dimensions changed")
                kwargs=dict(imgsz=960,conf=.5,verbose=False,classes=None,half=False,max_det=300)
                if device is not None:kwargs["device"]=device
                result=pose_model.predict(image,**kwargs)[0]
                if result.keypoints is None or result.boxes is None or result.keypoints.conf is None:
                    pose_cache[f]=[]
                else:
                    pose_cache[f]=list(zip(result.boxes.xyxy.cpu().numpy(),
                      result.keypoints.xy.cpu().numpy(),result.keypoints.conf.cpu().numpy()))
        finally:cap.release()
    support=turns+extra+[e for e in base if e.get("source")!="shadow_convergence"]
    def close(e,b):
        return (abs(b["frame"]-e["frame"])<=3 and e.get("image_xy") is not None
                and b.get("image_xy") is not None and math.dist(e["image_xy"],b["image_xy"])<=15*scale)
    def v5_flag(e):
        if id(e) in dup:return "duplicate_sparse"
        point=e.get("image_xy")
        if point is not None:
            distance=floor_limit(snapshots.get(e["frame"]),point,5.,scale)
            if distance is not None and distance< -12*scale:return "above_floor_limit"
        if e.get("source")=="shadow_convergence":
            status,_=shadow_motion_check(e,track,scale,fps)
            if status=="weak_shadow" and not any(close(e,b) for b in support):return "weak_shadow"
        return None
    def player(e):
        return player_flag(e,pose_cache.get(e["frame"],[]),track,scale)[0]
    def volley(e):
        return volley_flag(e,pose_cache.get(e["frame"],[]),scale)
    deferred=[]
    def defer(e,reason):deferred.append(_review_event(e,spans,fps,"deferred",reason))
    final=[]
    for e in merged:
        flag=v5_flag(e) or player(e)
        if flag:defer(e,flag)
        else:final.append(e)
    retained=[]
    for e in final:
        if smooth_rising_shadow(e,track,scale,fps) is not None:defer(e,"smooth_rising_shadow")
        elif contradictory_sparse(e,track,scale) is not None:defer(e,"contradictory_sparse")
        else:retained.append(e)
    rec=[]
    for e in recovered:
        if any(close(e,b) for b in final):continue
        flag=v5_flag(e) or player(e)
        if flag:defer(e,flag)
        else:rec.append(e)
    frozen=merge(retained,rec,scale)
    kept=[]
    for e in frozen:
        if volley(e) is not None:defer(e,"possible_volley")
        elif smooth_shadow_v8(e,track,scale,fps) is not None and not any(close(e,b) for b in support):
            defer(e,"smooth_shadow")
        else:kept.append(e)
    extra8=[]
    for e in refined:
        if any(close(e,b) for b in kept):continue
        flag=v5_flag(e) or player(e)
        if flag or volley(e) is not None:defer(e,flag or "possible_volley")
        else:extra8.append(e)
    v8=merge(kept,extra8,scale)
    out=[]
    for e in v8:
        smooth=sparse_smooth_shadow(e,track,scale,fps,spans)
        corroborated=any(b is not e and b.get("source")!="shadow_convergence" and close(e,b) for b in support+v8)
        if smooth is not None and not corroborated:defer(e,"sparse_smooth_shadow")
        else:out.append(_review_event(e,spans,fps,"retained"))
    def final_racket_filter(items):
        kept=[]
        for e in items:
            local_poses={f:pose_cache.get(f,[]) for f in range(e['frame']-radius,e['frame']+radius+1)
                         if any(s['start']<=e['frame']<=s['end'] and s['start']<=f<=s['end'] for s in spans)}
            reason=temporal_paddle_flag(e,local_poses,events,scale,fps)
            if not reason and rally_recovery:
                span = next((s for s in spans if s['start']<=e['frame']<=s['end']),None)
                margin = max(2,round(.09*fps))
                if span and span['start']+margin<=e['frame']<=span['end']-margin:
                    reason=stroke_reversal(e,local_poses.get(e['frame'],[]),track,scale,fps)
            if reason:
                deferred.append(dict(e,proposal_status="deferred",review_reason=reason))
            else:kept.append(e)
        return kept
    out=final_racket_filter(out)
    if gap_experimental:
        baseline_frames=[e["frame"] for e in out]
        baseline=list(out)
        previous_deferred=list(deferred)
        flags=[];kept=[];added=[];gap_deferred=[]
        for e in baseline:
            f=e["frame"]
            flag=weak_exit(e,track,scale) if any(s["start"]<=f-3 and f+4<=s["end"] for s in spans) else None
            if flag is None:kept.append(e);continue
            flags.append(flag)
            item=dict(e,proposal_status="deferred",review_reason=flag["reason"],weak_exit_evidence=flag)
            deferred.append(item)
        for e in gap_candidates:
            if any(close(e,b) for b in baseline+kept):continue
            reason=v5_flag(e) or player(e)
            if reason is None and volley(e) is not None:reason="possible_volley"
            if reason is None:
                blocked=next((b for b in previous_deferred if close(e,b)),None)
                if blocked is not None:reason="overlapping_v81_deferred:"+blocked.get("review_reason","unknown")
            item=_review_event(e,spans,fps,"deferred" if reason else "retained",reason)
            item["gap_evidence"]={k:e[k] for k in ("missing_interval","confidence","velocity_px_frame")}
            if reason:deferred.append(item);gap_deferred.append(item["frame"])
            else:kept.append(item);added.append(item["frame"])
        timed_added=[];timed_deferred=[]
        for e in timed_candidates:
            left,right=e["measured_fit"]["bracket_frames"]
            # No replacement of existing candidates or promotion of rejected
            # turns from the same local contact interval.
            overlaps=lambda q:left-1<=q["frame"]<=right+1 and q.get("image_xy") is not None and math.dist(q["image_xy"],e["image_xy"])<=30*scale
            if any(overlaps(q) for q in baseline+kept):continue
            reason=v5_flag(e) or player(e)
            if reason is None and volley(e) is not None:reason="possible_volley"
            if reason is None and any(overlaps(q) for q in deferred):reason="overlapping_deferred"
            if reason is None and any(q.get("type")=="hit" and q.get("source")!="trajectory_inference" and abs(q["t"]-e["t"])<.12 and q.get("image_xy") is not None and math.dist(q["image_xy"],e["image_xy"])<20*scale for q in events):reason="near_observed_hit"
            item=_review_event(e,spans,fps,"deferred" if reason else "retained",reason)
            if reason:deferred.append(item);timed_deferred.append(item["frame"])
            else:kept.append(item);timed_added.append(item["frame"])
        occluded_added=[];occluded_deferred=[]
        if occluded_candidates:
            from .occluded_bounce import occlusion_context
        for e in occluded_candidates:
            if any(close(e,b) for b in kept):continue
            reason=v5_flag(e)
            poses=pose_cache.get(e["frame"],[])
            if reason is None and not occlusion_context(e,poses,scale):reason="no_occlusion_context"
            observed_hit=any(q.get("type")=="hit" and q.get("source")!="trajectory_inference"
                             and abs(q["t"]-e["t"])<.15 and q.get("image_xy") is not None
                             and math.dist(q["image_xy"],e["image_xy"])<30*scale for q in events)
            if reason is None and observed_hit:reason="near_observed_hit"
            if reason is None and (player(e) or volley(e)):
                reason="occluded_hand_or_paddle"
                e=dict(e,occlusion_review=True)
            # Existing explicit deferrals cannot be silently upgraded by a gap fit.
            if reason is None and any(close(e,b) for b in deferred):reason="overlapping_deferred"
            item=_review_event(e,spans,fps,"deferred" if reason else "retained",reason)
            if reason:deferred.append(item);occluded_deferred.append(item["frame"])
            else:kept.append(item);occluded_added.append(item["frame"])
        out=sorted(final_racket_filter(kept),key=lambda e:e["frame"])
        for e in out+deferred:
            e.update(bounce_version="8.2",ground_evidence="experimental_v82",line_call_reason="experimental_v82")
        return dict(version="8.2",retained=out,deferred=deferred,pose_frames=len(wanted),
                    gap_audit=dict(v81_retained_frames=baseline_frames,added_frames=added,
                                   weak_exit_flags=flags,gap_deferred_frames=gap_deferred,
                                   timed_candidates=len(timed_candidates),timed_added_frames=timed_added,timed_deferred_frames=timed_deferred,
                                   rally_candidates=len(rally_candidates),
                                   occluded_candidates=len(occluded_candidates),occluded_added_frames=occluded_added,
                                   occluded_deferred_frames=occluded_deferred),
                    note="Experimental candidates only. No automatic IN/OUT.")
    return dict(version="8.1",retained=out,deferred=deferred,pose_frames=len(wanted),
                note="All candidates require review. No automatic IN/OUT.")
