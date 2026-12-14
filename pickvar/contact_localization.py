"""Localize a measured 2D flight break without treating it as ground proof."""
import numpy as np


def fit_contact_center(ball, frame, fps, window_s=.13):
    """Return the best supported intersection of two local measured flight legs.

    The result is the projected ball CENTER, not the physical floor contact.
    No extrapolation beyond the bracketing observations or predicted samples.
    """
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(frame):
        return None
    span=max(4., fps*window_s)
    points=sorted((p for p in ball if p.get('state')=='det' and
                   abs(p['f']-frame)<=span), key=lambda p:p['f'])
    if len(points)<6 or len({p.get('seg') for p in points})!=1:
        return None
    frames=np.array([p['f'] for p in points],float)
    ts=np.array([p.get('t',p['f']/fps) for p in points],float)
    xy=np.array([[p['x'],p['y']] for p in points],float)
    if not all(np.isfinite(a).all() for a in (frames,ts,xy)):
        return None
    if min(np.diff(ts))<=0 or max(np.diff(ts))>min(.12,3.1/fps):
        return None
    base=float(np.interp(frame,frames,ts))
    t=ts-base
    best=None
    for i in range(3,len(points)-2):
        if not frames[i-1]-1<=frame<=frames[i]+1:
            continue
        a=np.polyfit(t[:i],xy[:i],1)
        b=np.polyfit(t[i:],xy[i:],1)
        dv=a[0]-b[0]; den=float(dv@dv)
        if den<25 or a[0][1]<=0 or b[0][1]>=0:
            continue
        at=-float((a[1]-b[1])@dv)/den
        if not t[i-1]<=at<=t[i]:
            continue
        left=a[0]*at+a[1];right=b[0]*at+b[1]
        miss=float(np.linalg.norm(left-right))
        residual=np.vstack([t[:i,None]*a[0]+a[1]-xy[:i],
                            t[i:,None]*b[0]+b[1]-xy[i:]])
        rms=float(np.sqrt(np.mean(np.sum(residual**2,axis=1))))
        speed=max(np.linalg.norm(a[0]),np.linalg.norm(b[0]))
        if miss>max(2.,speed/fps*.35) or rms>max(2.,speed/fps*.2):
            continue
        smooth=np.column_stack([np.polyval(np.polyfit(t,xy[:,k],2),t) for k in (0,1)])
        smooth_rms=float(np.sqrt(np.mean(np.sum((smooth-xy)**2,axis=1))))
        if smooth_rms<=rms*1.3+.5:
            continue
        score=miss+rms
        if best is None or score<best[0]:
            best=(score,dict(center_image_xy=((left+right)/2).tolist(),
                             contact_frame=float(np.interp(at,t,frames)),
                             contact_time=float(at+base),
                             fit_residual_px=rms,leg_mismatch_px=miss,
                             support_frames=[int(v) for v in frames],
                             bracket_frames=[int(frames[i-1]),int(frames[i])],
                             localization_method='measured_two_leg_intersection'))
    return best[1] if best else None


def refine_bounce_locations(events, ball, fps, view):
    """Refine estimated side-view bounces only; preserve user and shadow evidence."""
    if view!='side':
        return events
    result=[]
    for original in events:
        e=dict(original)
        if e.get('type')=='bounce' and e.get('ground_contact')=='estimated':
            fit=fit_contact_center(ball,e['frame_exact'],fps)
            if fit is None:fit=fit_contact_center(ball,e['frame_exact'],fps,window_s=.20)
            if fit is not None:
                e.update(fit)
                if e.get("measured_fit") is not None:
                    # Replace old fit evidence together with the refined
                    # center and timestamp; don't pair two different fits.
                    e["measured_fit"]={k:fit[k] for k in
                        ("center_image_xy","contact_frame","support_frames","bracket_frames",
                         "fit_residual_px","leg_mismatch_px")}
                e.update(image_xy=fit['center_image_xy'],ground_frame=fit['contact_frame'],
                         ground_time=fit['contact_time'],frame_exact=fit['contact_frame'],
                         frame=round(fit['contact_frame']),t=fit['contact_time'],
                         image_uncertainty_px=max(e.get('image_uncertainty_px',0),
                                                  fit['fit_residual_px']+fit['leg_mismatch_px']/2),
                         needs_review=True)
        result.append(e)
    return sorted(result,key=lambda e:e['frame_exact'])
