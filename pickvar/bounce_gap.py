"""Measured short-gap turns and weak exit flags, frozen from offline audit."""
import math
import numpy as np

def gap_turns(track,spans,scale):
    out=[]
    for span in spans:
        lo,hi=int(span["start"]),int(span["end"])
        for f in range(lo+4,hi-2):
            center=track.get(f)
            if not center or center.get("state")!="det" or center.get("conf",0)<.25:continue
            seg=center.get("seg")
            def same(k,min_conf):
                p=track.get(k)
                return p is not None and p.get("seg")==seg and p.get("state")=="det" and p.get("conf",0)>=min_conf
            if not all(same(k,.15) for k in range(f+1,f+4)):continue
            for gap in (2,3):
                if not all(same(k,.07) for k in (f-gap-1,f-gap)):continue
                # Missing samples must not conceal another measured turn or a segment break.
                if any(track.get(k,{}).get("state")=="det" or
                       (k in track and track[k].get("seg")!=seg)
                       for k in range(f-gap+1,f)):continue
                fs=[f-gap-1,f-gap,f,f+1,f+2,f+3]
                pts=[track[k] for k in fs]
                z=np.array([[p["x"],p["y"]] for p in pts],float)
                if not np.isfinite(z).all():continue
                v=np.diff(z,axis=0)/np.diff(fs)[:,None]
                if np.max(np.linalg.norm(v,axis=1))>45*scale:continue
                if min(v[0,1],v[1,1])<2*scale or max(v[2:,1])>-.8*scale:continue
                if not .20<=-v[2,1]/v[1,1]<=1.5:continue
                if abs(v[0,1]-v[1,1])>max(3*scale,.45*v[1,1]):continue
                if abs(v[0,0]-v[1,0])>max(3*scale,.40*abs(v[1,0])):continue
                if np.max(np.abs(v[2:,0]-v[1,0]))>max(4*scale,.60*abs(v[1,0])):continue
                if np.max(np.abs(v[3:,1]-v[2,1]))>max(3*scale,.60*abs(v[2,1])):continue
                if any(p.get("t") is None for p in pts):continue
                dt=np.diff([float(p["t"]) for p in pts])/np.diff(fs)
                if not np.isfinite(dt).all() or min(dt)<=0 or max(dt)>2.5*min(dt):continue
                out.append(dict(frame=f,image_xy=z[2].tolist(),source="gap_supported_track_turn",
                                evidence_frames=fs,missing_interval=gap-1,confidence=[p["conf"] for p in pts],
                                velocity_px_frame=np.round(v,3).tolist(),review_only=True))
                break
    return out


def weak_exit(event,track,scale):
    if event.get("source")!="curved_side_floor":return None
    f=int(event["frame"])
    pts=[track.get(k) for k in range(f-3,f+2)]
    if any(p is None or p.get("state")!="det" for p in pts):return None
    if len({p.get("seg") for p in pts})!=1:return None
    if min(p.get("conf",0) for p in pts[:-1])<.15 or pts[-1].get("conf",1)>=.10:return None
    z=np.array([[p["x"],p["y"]] for p in pts],float)
    if event.get("image_xy") is None or math.dist(z[-2],event["image_xy"])>8*scale:return None
    v=np.diff(z,axis=0)
    if min(v[:3,1])<1.5*scale or v[3,1]>-2*scale:return None
    if np.linalg.norm(v[3])<1.8*np.linalg.norm(np.mean(v[:3],axis=0)):return None
    seg=pts[-1].get("seg")
    if any(track.get(k,{}).get("state")=="det" and track[k].get("seg")==seg for k in range(f+2,f+5)):return None
    return dict(frame=f,source=event["source"],exit_conf=pts[-1]["conf"],
                velocity_px_frame=np.round(v,3).tolist(),reason="isolated_weak_abrupt_exit",review_only=True)




def support_confidence_tier(before,after,weak_floor=None,anchor_conf=.10):
    """A low-score track is only eligible for further measured-box checks.
    Each leg must contain an acquisition-quality anchor. Never accept
    predicted samples or scores below the configured tracker floor.
    """
    if not before or not after:return None
    points=before+after
    if any(p.get("state")!="det" for p in points):return None
    scores=[float(p.get("conf",0)) for p in points]
    if not all(math.isfinite(c) and 0<=c<=1 for c in scores):return None
    if min(scores)>=.15:return "strong"
    if weak_floor is None or not 0<weak_floor<=anchor_conf<=1:return None
    if min(scores)<weak_floor:return None
    if max(scores[:len(before)])<anchor_conf or max(scores[len(before):])<anchor_conf:return None
    return "box_recheck_required"


def timed_gap_turns(track,spans,fps,scale,*,weak_floor=None,anchor_conf=.10):
    """Strong measured down/up turn straddling one or two missing frames.
    Use presentation times, not frame-index velocities. No labels or
    extrapolation beyond the two bracketing observations.
    """
    out=[]
    for span in spans:
        lo,hi=span["start"],span["end"]
        measured=sorted(k for k,p in track.items() if lo<=k<=hi and p.get("state")=="det")
        for i in range(2,len(measured)-3):
            fs=measured[i-2:i+4]
            left,right=fs[2:4]
            if right-left not in (2,3):continue
            if any(b-a!=1 for a,b in zip(fs[:2],fs[1:3])) or any(b-a!=1 for a,b in zip(fs[3:5],fs[4:])):continue
            pts=[track[k] for k in fs]
            seg=pts[0].get("seg")
            if seg is None or any(p.get("seg")!=seg for p in pts):continue
            tier=support_confidence_tier(pts[:3],pts[3:],weak_floor,anchor_conf)
            if tier is None:continue
            if any(k in track and track[k].get("seg")!=seg for k in range(left+1,right)):continue
            if any(p.get("t") is None for p in pts):continue
            times=np.array([p["t"] for p in pts],float)
            z=np.array([[p["x"],p["y"]] for p in pts],float)
            if not np.isfinite(times).all() or not np.isfinite(z).all():continue
            dt=np.diff(times)
            if min(dt)<=0 or dt[2]>.15 or max(dt[[0,1,3,4]])>.10 or times[-1]-times[0]>.35:continue
            ts=(times-times[2])*fps
            a=np.polyfit(ts[:3],z[:3],1);b=np.polyfit(ts[3:],z[3:],1)
            vin,vout=a[0],b[0]
            speed=float(np.linalg.norm(vin))
            if not 2*scale<=vin[1]<=45*scale or not -45*scale<=vout[1]<=-.8*scale:continue
            if max(speed,float(np.linalg.norm(vout)))>45*scale or not .2<=-vout[1]/vin[1]<=1.5:continue
            if abs(vin[0]-vout[0])>max(3*scale,.4*speed):continue
            # Require both directly observed legs to agree in y direction.
            if min(np.diff(z[:3,1]))<=0 or max(np.diff(z[3:,1]))>=0:continue
            dv=vin-vout
            at=-float((a[1]-b[1])@dv)/max(float(dv@dv),1e-9)
            if not 0<at<ts[3]:continue
            pin,pout=a[1]+vin*at,b[1]+vout*at
            miss=float(np.linalg.norm(pin-pout))
            residual=np.vstack([ts[:3,None]*vin+a[1]-z[:3],ts[3:,None]*vout+b[1]-z[3:]])
            rms=float(np.sqrt(np.mean(np.sum(residual**2,axis=1))))
            if miss>2.5*scale or rms>2.5*scale:continue
            smooth=np.column_stack([np.polyval(np.polyfit(ts,z[:,j],2),ts) for j in (0,1)])
            smooth_rms=float(np.sqrt(np.mean(np.sum((smooth-z)**2,axis=1))))
            if smooth_rms<=rms*1.25+.4*scale:continue
            exact=float(np.interp(at,ts,fs))
            f=round(exact)
            if not left<f<right:continue
            center=((pin+pout)/2).tolist()
            out.append(dict(type="bounce",frame=f,frame_exact=exact,t=float(times[2]+at/fps),
                source="timed_gap_floor",image_xy=center,ground_contact="estimated",
                ground_evidence="measured_flight_break",evidence_frames=fs,
                measured_fit=dict(center_image_xy=center,contact_frame=exact,
                    support_frames=fs,bracket_frames=[left,right],
                    fit_residual_px=rms,leg_mismatch_px=miss),
                review_only=True))
    return out
