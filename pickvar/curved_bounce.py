"""Continuous two-leg ballistic image fits with shared acceleration.

Measured observations only. This proposes review candidates, not ground proof.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import minimize_scalar


def curved_bounce_candidates(points, fps, *, image_width=1280, max_missing=4, diagnostics=None, allow_image_support=False,
                             max_gap_s=.20, max_span_s=.50, allow_leg_restart=False):
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(image_width) or image_width <= 0:
        raise ValueError("Invalid FPS or image width")
    if not all(math.isfinite(v) and v > 0 for v in (max_gap_s, max_span_s)):
        raise ValueError("Invalid gap or span limit")
    counts=diagnostics if diagnostics is not None else {}
    def count(reason):counts[reason]=counts.get(reason,0)+1
    pts=[p for p in points if p.get('state')=='det' or (allow_image_support and p.get('state')=='image_det')]
    scale=image_width/1280.
    out=[]
    for split in range(3,len(pts)-2):
        for left,right in ((3,4),(4,3),(4,4),(5,4),(4,5)):
            if split<left or len(pts)-split<right:continue
            group=pts[split-left:split+right]
            if len({(p['scene'],p.get('geometry_epoch',0)) for p in group})!=1:continue
            if allow_leg_restart:
                if any(len({p['seg'] for p in leg})!=1 for leg in (group[:left],group[left:])):continue
            elif len({p['seg'] for p in group})!=1:continue
            if any(p.get('state')=='image_det' for p in group) and sum(p.get('state')=='det' for p in group)<2:continue
            frames=np.array([p['f'] for p in group],float)
            times=np.array([p.get('t',p['f']/fps) for p in group],float)
            xy=np.array([[p['x'],p['y']] for p in group],float)/scale
            if not np.isfinite(times).all() or not np.isfinite(xy).all():continue
            if min(np.diff(frames))<=0 or max(np.diff(frames))>max_missing+1:continue
            if min(np.diff(times))<=0 or max(np.diff(times))>max_gap_s or times[-1]-times[0]>max_span_s:continue
            count('curved_windows')
            t=(times-times[left-1])*60
            vin0=np.polyfit(t[:left],xy[:left],1)[0]
            vout0=np.polyfit(t[left:],xy[left:],1)[0]
            if vin0[1]<=0 or vin0[1]-vout0[1]<.85:
                count('curved_no_turn');continue
            def fit(at):
                hinge=np.maximum(0,t-at)
                ax=np.column_stack((np.ones(len(t)),t,hinge))
                ay=np.column_stack((np.ones(len(t)),t,t*t,hinge))
                cx=np.linalg.lstsq(ax,xy[:,0],rcond=None)[0]
                cy=np.linalg.lstsq(ay,xy[:,1],rcond=None)[0]
                predicted=np.column_stack((ax@cx,ay@cy))
                return float(np.sum((predicted-xy)**2)),cx,cy,predicted
            solution=minimize_scalar(lambda at:fit(at)[0],bounds=(0.,t[left]),method='bounded',options={'xatol':1e-5})
            at=float(solution.x);sse,cx,cy,predicted=fit(at)
            # Include endpoint impacts: a true contact may be measured directly.
            for edge in (0.,t[left]):
                candidate=fit(edge)
                if candidate[0]<sse:at=edge;sse,cx,cy,predicted=candidate
            vin=np.array([cx[1],cy[1]+2*cy[2]*at]);vout=vin+np.array([cx[2],cy[3]])
            speed=float(np.linalg.norm(vin));impulse=vin-vout
            # Positive shared image-down curvature and abrupt vertical slowdown,
            # and bounded sideways impulse. No camera/meter accuracy is inferred.
            if not (.015<=cy[2]<=1.5 and speed>1.5 and vin[1]>.65 and
                    vout[1]<.65*vin[1] and impulse[1]>max(.85,.28*speed) and
                    abs(impulse[0])<max(1.5,.55*speed)):
                count('curved_physics');continue
            residual=np.linalg.norm(predicted-xy,axis=1)
            if max(residual)>max(2.,.20*speed):
                count('curved_residual');continue
            smooth=np.column_stack([np.polyval(np.polyfit(t,xy[:,axis],2),t) for axis in (0,1)])
            smooth_error=float(np.mean(np.sum((smooth-xy)**2,axis=1)))
            error=sse/len(t)
            # Extra model parameters must explain a substantial discontinuity.
            if smooth_error<2*error+.50:
                count('curved_smooth');continue
            center=np.array([cx[0]+cx[1]*at,cy[0]+cy[1]*at+cy[2]*at*at])*scale
            radii=[p['radius_px'] for p in group if p.get('radius_px') is not None]
            frame=float(np.interp(at,t,frames))
            rounded = np.flatnonzero(frames == round(frame))
            fitted_sample = (predicted[rounded[0]]*scale).tolist() if rounded.size else None
            out.append(dict(rounded_fit_xy=fitted_sample,frame_exact=frame,frame=round(frame),t=float(times[left-1]+at/60),scene=group[0]['scene'],
                            ball_center_px=center.tolist(),radius_px=float(np.median(radii)) if len(radii)>=3 else None,
                            ground_contact='candidate',ground_evidence='measured_curved_flight_impulse',
                            fit_residual_px=float(max(residual)*scale),strength=smooth_error/(error+.25),
                            evidence_frames=frames.astype(int).tolist(),rejected_frames=[],missing_frames=int(sum(np.diff(frames)-1)),
                            window_policy='curved',leg_sizes=[left,right],shared_acceleration_reference=float(2*cy[2]),
                            impact_speed_ratio=float(np.linalg.norm(vout)/speed)))
            count('curved_accepted')
    return out
