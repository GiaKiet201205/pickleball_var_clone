"""Measured rally-floor proposals independent of inside/outside court location."""
from __future__ import annotations

import bisect
import math

import cv2
import numpy as np
from .court import CourtHomography, COURT_W, COURT_L

from .bounce_gap import support_confidence_tier
from .curved_bounce import curved_bounce_candidates
from .video_bounce import fit_bounce_candidates


def outward_approach(before, outline, fps, scale):
    """Bounded alternative to inside history: measured motion away from this court.

    Require a recent approach near its boundary and a backward continuation into
    the primary court. An isolated neighbouring-court trajectory is insufficient.
    """
    if len(before)<3:return False
    xy=np.array([[p['x'],p['y']] for p in before],float)
    times=np.array([p.get('t',p['f']/fps) for p in before],float)
    if not np.isfinite(xy).all() or not np.isfinite(times).all() or min(np.diff(times))<=0:return False
    distance=np.array([cv2.pointPolygonTest(outline,tuple(p),True) for p in xy])
    if distance[0]<-60*scale or distance[-1]>-20*scale:return False
    if distance[0]-distance[-1]<6*scale or max(np.diff(distance))>scale:return False
    velocity=np.polyfit(times-times[-1],xy,1)[0]
    if not any(cv2.pointPolygonTest(outline,tuple(xy[0]-velocity*dt),False)>=0
               for dt in (.05,.10,.20,.30)):return False
    return True


def short_exit_candidates(points, fps, scale):
    """Four measured incoming samples and only two available outgoing samples.

    A stricter local linear impulse fit; no extrapolated contact after last seen.
    Independent player/paddle vetoes and measured OUT geometry are still needed.
    """
    found=[]
    for split in range(4,len(points)-1):
        group=points[split-4:split+2]
        if any(p.get('state')!='det' for p in group):continue
        if len({(p['scene'],p.get('seg'),p.get('geometry_epoch',0)) for p in group})!=1:continue
        # Full outgoing legs belong to the ordinary fit, not this fallback.
        if split+2<len(points) and points[split+2].get('seg')==group[0].get('seg') and points[split+2].get('t',points[split+2]['f']/fps)-group[-1].get('t',group[-1]['f']/fps)<=.15:continue
        fs=[p['f'] for p in group];times=np.array([p.get('t',p['f']/fps) for p in group],float)
        xy=np.array([[p['x'],p['y']] for p in group],float)/scale
        if not np.isfinite(times).all() or not np.isfinite(xy).all():continue
        if min(np.diff(times))<=0 or max(np.diff(times))>.10 or times[-1]-times[0]>.35:continue
        if min(np.diff(fs))<=0 or max(np.diff(fs))>min(4,max(2,round(fps*.12))):continue
        t=(times-times[3])*60
        vin,a=np.polyfit(t[:4],xy[:4],1);vout,b=np.polyfit(t[4:],xy[4:],1)
        speed=float(np.linalg.norm(vin));impulse=vin-vout
        if not (1.5<speed<45 and vin[1]>1 and vout[1]<-.65 and
                impulse[1]>max(1.5,.4*speed) and abs(impulse[0])<max(1.,.35*speed)):continue
        at=-float((a-b)@impulse)/float(impulse@impulse)
        if not 0<at<t[4]:continue
        pin,pout=a+vin*at,b+vout*at
        mismatch=float(np.linalg.norm(pin-pout))
        residual=float(max(np.linalg.norm(t[:4,None]*vin+a-xy[:4],axis=1)))
        if mismatch>1.5 or residual>1.5:continue
        smooth=np.column_stack([np.polyval(np.polyfit(t,xy[:,axis],2),t) for axis in (0,1)])
        error=float(np.mean(np.sum((smooth-xy)**2,axis=1)))
        if error<2*residual**2+.75:continue
        exact=float(np.interp(at,t,fs))
        # Keep inferred points between observations, away from frame boundaries.
        if not fs[3]<round(exact)<fs[4]:continue
        found.append(dict(frame_exact=exact,frame=round(exact),t=float(times[3]+at/60),
            ball_center_px=((pin+pout)*.5*scale).tolist(),evidence_frames=fs,
            fit_residual_px=max(residual,mismatch)*scale,strength=error/(residual**2+.25),
            window_policy='short_exit_linear',short_exit_estimate=True,
            impact_speed_ratio=float(np.linalg.norm(vout)/speed)))
    return found


def measured_floor_proposals(track, spans, fps, scale, *, weak_floor=None, anchor_conf=.10, snapshots=None):
    """Use the same measured impulse criteria on court and in the visible runoff.

    These are 2D candidates, not floor confirmations. Existing player, paddle,
    shadow and scene checks still apply before retaining a proposal.
    """
    found=[]
    for span in spans:
        points=[dict(p,scene=span.get('scene_id',0)) for f,p in sorted(track.items())
                if span['start']<=f<=span['end'] and p.get('state')=='det']
        candidates=fit_bounce_candidates(points,fps,image_width=1280*scale,leg_points=4,
                                         adaptive_windows=True,size_aware=True)
        candidates+=curved_bounce_candidates(points,fps,image_width=1280*scale)
        candidates+=short_exit_candidates(points,fps,scale)
        for e in candidates:
            fs=e['evidence_frames'];split=bisect.bisect_right(fs,e['frame_exact'])
            if split<3 or len(fs)-split<(2 if e.get("short_exit_estimate") else 3):continue
            before=[track[k] for k in fs[:split]];after=[track[k] for k in fs[split:]]
            tier=support_confidence_tier(before,after,weak_floor,anchor_conf)
            if tier is None:continue
            center=e['ball_center_px'];exact=e['frame_exact']
            # Keep runoff eligible, while requiring an outside-only object to
            # be associated with the main court flight, not a neighbouring court.
            context_verified=False
            if snapshots:
                fresh=[f for f in snapshots if f<=e['frame'] and e['frame']-f<=max(1,round(.5*fps)) and snapshots[f] is not None]
                projection=snapshots[max(fresh)] if fresh else None
                if projection is not None:
                    try:
                        outline=CourtHomography(projection['H']).court_to_image([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
                    except (ValueError,np.linalg.LinAlgError):continue
                    if not np.isfinite(outline).all():continue
                    outline=np.float32(outline)
                    context_verified=True
                    if cv2.pointPolygonTest(outline,tuple(center),True)<-20*scale:
                        history=[p for p in points if e['frame']-2*fps<=p['f']<=e['frame'] and p.get('seg')==before[0].get('seg')]
                        if (sum(cv2.pointPolygonTest(outline,(float(p['x']),float(p['y'])),True)>=-20*scale for p in history)<2
                                and not outward_approach(before,outline,fps,scale)):continue
            if e.get('short_exit_estimate') and not context_verified:continue
            # A rounded measured contact must agree with its observed center.
            measured=track.get(e['frame'])
            subframe = False
            if measured is not None and measured.get('state')=='det':
                sample = [measured['x'],measured['y']]
                if math.dist(center,sample)>10*scale:
                    # Compare like timestamps on fast flights. Require the rounded
                    # sample in the fit and a tight measured bracket for the proxy.
                    fitted = e.get('rounded_fit_xy')
                    if (fitted is None or e['frame'] not in fs or fs[split]-fs[split-1]!=1
                            or not fs[split-1]<exact<fs[split]
                            or e['fit_residual_px']>2.5*scale
                            or math.dist(fitted,sample)>2.5*scale):
                        continue
                    subframe = True
            fit=dict(center_image_xy=center,contact_frame=exact,support_frames=fs,
                     bracket_frames=[fs[split-1],fs[split]],fit_residual_px=e['fit_residual_px'],
                     leg_mismatch_px=0.,fit_kind=e['window_policy'],subframe_proxy=subframe)
            found.append(dict(type='bounce',frame=e['frame'],frame_exact=exact,t=e['t'],
                              source='short_exit_floor' if e.get('short_exit_estimate') else 'measured_rally_floor',image_xy=center,scene_id=span.get('scene_id',0),
                              ground_contact='unconfirmed',ground_evidence='measured_flight_break',
                              evidence_frames=fs,measured_fit=fit,support_tier=tier,
                              review_only=True,needs_review=True,score=e['strength'],court_context_verified=context_verified,
                              short_exit_estimate=e.get('short_exit_estimate',False),
                              impact_speed_ratio=e.get('impact_speed_ratio')))
    selected=[]
    for e in sorted(found,key=lambda e:e['score'],reverse=True):
        if any(abs(e['frame_exact']-p['frame_exact'])<=2 and math.dist(e['image_xy'],p['image_xy'])<=15*scale for p in selected):continue
        selected.append(e)
    return sorted(selected,key=lambda e:e['frame_exact'])
