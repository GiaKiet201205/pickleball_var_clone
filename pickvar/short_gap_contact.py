"""Bound a missing contact by measured flight legs; never fabricate detections."""
import numpy as np


def fit_short_gap(ball, frame, fps, scale=1., max_missing=3):
    if (not np.isfinite(fps) or fps<=0 or not np.isfinite(frame)
            or not np.isfinite(scale) or scale<=0):
        return None
    window=max(7.,fps*.14)
    points=sorted((p for p in ball if p.get('state')=='det' and not p.get('display_recovered')
                   and abs(p['f']-frame)<=window),key=lambda p:p['f'])
    before=[p for p in points if p['f']<frame][-5:]
    after=[p for p in points if p['f']>frame][:5]
    if len(before)<4 or len(after)<4:
        return None
    count=min(len(before),len(after))
    before,after=before[-count:],after[:count]
    samples=before+after
    fs=np.asarray([p['f'] for p in samples],float)
    if len({p.get('seg') for p in samples})!=1 or samples[0].get('seg') is None:
        return None
    if len({p['scene_id'] for p in samples if p.get('scene_id') is not None})>1:
        return None
    # Four or five observations per leg; exactly one bounded hole.
    if (np.any(abs(np.diff(fs[:count])-1)>1e-5) or np.any(abs(np.diff(fs[count:])-1)>1e-5)
            or not 2-1e-5<=fs[count]-fs[count-1]<=max_missing+1+1e-5):
        return None
    if any(fs[count-1]<p['f']<fs[count] for p in points):
        return None
    times=np.asarray([p.get('t',p['f']/fps) for p in samples],float)
    xy=np.asarray([[p['x'],p['y']] for p in samples],float)
    if not all(np.isfinite(a).all() for a in (fs,times,xy)) or np.any(np.diff(times)<=0):
        return None
    # Source timestamps must agree with the source-frame gap; network or
    # repeated-frame timing cannot become an acceleration impulse.
    if np.any(abs(np.diff(times)*fps-np.diff(fs))>.35) or times[count]-times[count-1]>.14:
        return None
    base=times[count-1];ts=(times-base)*fps
    a=np.polyfit(ts[:count],xy[:count],1);b=np.polyfit(ts[count:],xy[count:],1)
    vin,vout=a[0],b[0];delta=vin-vout
    speed=float(np.linalg.norm(vin));out=float(np.linalg.norm(vout))
    if (min(speed,out)<.75*scale or max(speed,out)>65*scale
            or delta[1]<max(1.2*scale,.25*speed)
            or abs(delta[0])>max(1.5*scale,.35*speed)):
        return None
    at=-float((a[1]-b[1])@delta)/max(float(delta@delta),1e-9)
    if not ts[count-1]+1e-5<at<ts[count]-1e-5:
        return None
    pin=a[0]*at+a[1];pout=b[0]*at+b[1]
    mismatch=float(np.linalg.norm(pin-pout))
    fitted=np.vstack([ts[:count,None]*vin+a[1],ts[count:,None]*vout+b[1]])
    residual=float(np.sqrt(np.mean(np.sum((xy-fitted)**2,axis=1))))
    if mismatch>2*scale or residual>1.25*scale:
        return None
    if vin[1]>0 and vout[1]<0 and -vout[1]>1.45*vin[1]+max(.35*scale,2*residual):
        return None
    smooth=np.column_stack([np.polyval(np.polyfit(ts,xy[:,k],2),ts) for k in (0,1)])
    smooth_error=float(np.sqrt(np.mean(np.sum((xy-smooth)**2,axis=1))))
    if smooth_error<=max(1.8*residual,.6*scale):
        return None
    center=(pin+pout)/2
    if min(np.linalg.norm(center-xy[0]),np.linalg.norm(center-xy[-1]))<2*scale:
        return None
    exact=float(np.interp(at,ts,fs))
    if abs(exact-frame)>max_missing:
        return None
    return dict(center_image_xy=center.tolist(),contact_frame=exact,contact_time=float(base+at/fps),
                bracket_frames=[int(fs[count-1]),int(fs[count])],support_frames=[int(f) for f in fs],
                missing_frames=int(round(fs[count]-fs[count-1]-1)),fit_residual_px=residual,
                leg_mismatch_px=mismatch,incoming_velocity=vin.tolist(),outgoing_velocity=vout.tolist(),
                smooth_residual_px=smooth_error,localization_method='bounded_gap_leg_intersection')


def short_gap_landings(ball,fps,scale=1.):
    measured=sorted((p for p in ball if p.get('state')=='det' and not p.get('display_recovered')),
                    key=lambda p:p['f'])
    result=[]
    for index,(a,b) in enumerate(zip(measured,measured[1:])):
        if a.get('seg')!=b.get('seg') or not 2<=b['f']-a['f']<=4:
            continue
        local=measured[max(0,index-5):index+7]
        fit=fit_short_gap(local,(a['f']+b['f'])/2,fps,scale)
        if fit is None:
            continue
        f=fit['contact_frame']
        result.append(dict(type='bounce',source='bracketed_side_floor',frame=round(f),frame_exact=f,
            ground_frame=f,ground_time=fit['contact_time'],t=fit['contact_time'],
            image_xy=fit['center_image_xy'],ground_contact='estimated',
            ground_evidence='measured_legs_gap_intersection',unmeasured_contact=True,
            image_uncertainty_px=fit['fit_residual_px']+fit['leg_mismatch_px']/2,
            measured_fit=fit,floor_strength=fit['smooth_residual_px']/max(.2,fit['fit_residual_px']),
            needs_review=True,confidence='low'))
    return result
