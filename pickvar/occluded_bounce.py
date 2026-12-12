"""Short hidden-contact hypotheses from measured flight legs, never fake boxes."""
from __future__ import annotations

import math
import numpy as np

from .bounce_gap import support_confidence_tier


def occluded_gap_turns(track, spans, fps, scale, *, weak_floor=None, anchor_conf=.10):
    """Fit >=3 measured observations per side of a <=.30 s missing interval.

    A tracker may restart during occlusion. Each leg must be internally one
    segment, while the complete window must lie in one accepted scene span.
    The missing interval contains no measured points, regardless of confidence.
    This proposes an image-space impact; person/paddle context is checked later.
    """
    if not math.isfinite(fps) or fps<=0 or not math.isfinite(scale) or scale<=0:
        raise ValueError('Invalid FPS or image scale')
    found=[]
    for span in spans:
        measured=sorted(k for k,p in track.items() if span['start']<=k<=span['end'] and p.get('state')=='det')
        for split in range(3,len(measured)-2):
            fs=measured[split-3:split+3];left,right=fs[2:4]
            if not 2<=right-left<=min(10,max(3,round(.30*fps))):continue
            points=[track[k] for k in fs]
            if len({p.get('seg') for p in points[:3]})!=1 or len({p.get('seg') for p in points[3:]})!=1:continue
            scenes={p.get('scene_id',p.get('scene')) for p in points if p.get('scene_id',p.get('scene')) is not None}
            if len(scenes)>1 or (scenes and span.get('scene_id') not in scenes):continue
            if len({p.get('geometry_epoch',0) for p in points})!=1:continue
            tier=support_confidence_tier(points[:3],points[3:],weak_floor,anchor_conf)
            if tier is None:continue
            times=np.array([p.get('t',p['f']/fps) for p in points],float)
            xy=np.array([[p['x'],p['y']] for p in points],float)
            if not np.isfinite(times).all() or not np.isfinite(xy).all():continue
            dt=np.diff(times)
            if min(dt)<=0 or dt[2]>.30 or max(dt[[0,1,3,4]])>.10 or times[-1]-times[0]>.60:continue
            if max(np.diff(fs[:3]))>3 or max(np.diff(fs[3:]))>3:continue
            t=(times-times[2])*60
            vin,a=np.polyfit(t[:3],xy[:3],1);vout,b=np.polyfit(t[3:],xy[3:],1)
            speed=float(np.linalg.norm(vin));out=float(np.linalg.norm(vout))
            if not (.8*scale<vin[1]<45*scale and -45*scale<vout[1]<-.4*scale):continue
            if max(speed,out)>45*scale or not .15<=-vout[1]/vin[1]<=1.6:continue
            if abs(vin[0]-vout[0])>max(2*scale,.45*speed):continue
            if min(np.diff(xy[:3,1]))<=0 or max(np.diff(xy[3:,1]))>=0:continue
            impulse=vin-vout
            at=-float((a-b)@impulse)/max(1e-9,float(impulse@impulse))
            if not 0<at<t[3]:continue
            pin,pout=a+at*vin,b+at*vout
            miss=float(np.linalg.norm(pin-pout))
            residual=np.vstack((t[:3,None]*vin+a-xy[:3],t[3:,None]*vout+b-xy[3:]))
            rms=float(np.sqrt(np.mean(np.sum(residual**2,axis=1))))
            if miss>2.5*scale or np.max(np.linalg.norm(residual,axis=1))>2.5*scale:continue
            smooth=np.column_stack([np.polyval(np.polyfit(t,xy[:,axis],2),t) for axis in (0,1)])
            smooth_rms=float(np.sqrt(np.mean(np.sum((smooth-xy)**2,axis=1))))
            if smooth_rms<=1.5*rms+.5*scale:continue
            exact=float(np.interp(at,t,fs));center=((pin+pout)/2).tolist()
            if not left<round(exact)<right:continue
            margin=float(2.5*scale+rms+miss/2+.10*dt[2]*speed*60)
            found.append(dict(type='bounce',frame=round(exact),frame_exact=exact,t=float(times[2]+at/60),
                              source='occluded_gap_floor',image_xy=center,scene_id=span.get('scene_id',0),
                              ground_contact='unconfirmed',ground_evidence='measured_flight_break',
                              needs_review=True,review_only=True,occluded=True,evidence_frames=fs,
                              contact_interval_frames=[left,right],missing_interval=right-left-1,
                              measured_fit=dict(center_image_xy=center,contact_frame=exact,support_frames=fs,
                                  bracket_frames=[left,right],fit_residual_px=rms,leg_mismatch_px=miss,
                                  occlusion_margin_px=margin),
                              support_tier=tier))
    return found


def curved_occluded_turns(track, spans, fps, scale, *, weak_floor=None, anchor_conf=.10):
    """Long hidden turns are review hypotheses, never measured floor contacts.

    At least seven real samples, three per leg, same scene and geometry epoch.
    Tracker restart is permitted only between legs. Pose/paddle checks run later.
    """
    from .curved_bounce import curved_bounce_candidates
    found=[]
    for span in spans:
        points=[dict(p,scene=p.get('scene_id',p.get('scene',span.get('scene_id',0))))
                for f,p in sorted(track.items())
                if span['start']<=f<=span['end'] and p.get('state')=='det']
        for e in curved_bounce_candidates(points,fps,image_width=1280*scale,max_missing=10,
                    max_gap_s=.36,max_span_s=.75,allow_leg_restart=True):
            fs=e['evidence_frames'];split=e['leg_sizes'][0]
            left,right=fs[split-1:split+1]
            if not 2<=right-left<=11 or not left<e['frame']<right:continue
            if e['scene']!=span.get('scene_id',0):continue
            if any(track.get(f,{}).get('state')=='det' for f in range(left+1,right)):continue
            before=[track[f] for f in fs[:split]];after=[track[f] for f in fs[split:]]
            # Long intervals are allowed only across the hidden contact.
            if any(b['f']-a['f']>3 or b.get('t',b['f']/fps)-a.get('t',a['f']/fps)>.10
                   for leg in (before,after) for a,b in zip(leg,leg[1:])):continue
            tier=support_confidence_tier(before,after,weak_floor,anchor_conf)
            if tier is None:continue
            found.append(dict(type='bounce',frame=e['frame'],frame_exact=e['frame_exact'],t=e['t'],
                source='occluded_curved_floor',image_xy=e['ball_center_px'],scene_id=e['scene'],
                ground_contact='unconfirmed',ground_evidence='measured_curved_flight_impulse',
                occluded=True,marker_only=True,needs_review=True,review_only=True,
                evidence_frames=fs,contact_interval_frames=[left,right],missing_interval=right-left-1,
                support_tier=tier,score=e['strength'],fit_residual_px=e['fit_residual_px'],
                impact_speed_ratio=e['impact_speed_ratio'],
                shared_acceleration_reference=e['shared_acceleration_reference']))
    selected=[]
    for e in sorted(found,key=lambda e:e['score'],reverse=True):
        if any(abs(e['frame_exact']-p['frame_exact'])<=2 and math.dist(e['image_xy'],p['image_xy'])<=15*scale for p in selected):continue
        selected.append(e)
    return sorted(selected,key=lambda e:e['frame_exact'])


def partial_occluded_turns(track, spans, fps, scale, *, weak_floor=None, anchor_conf=.10):
    """A partly visible contact may be measured but hidden from linear-turn rules.

    Retain the measured sample; use a continuous curved fit only to propose
    contact timing. A later pose check determines occlusion/hand ambiguity.
    """
    from .curved_bounce import curved_bounce_candidates
    found=[]
    for span in spans:
        group=[dict(p,scene=span.get('scene_id',0)) for f,p in sorted(track.items())
               if span['start']<=f<=span['end'] and p.get('state')=='det']
        for candidate in curved_bounce_candidates(group,fps,image_width=1280*scale):
            f=candidate['frame'];measured=track.get(f)
            if measured is None or measured.get('state')!='det':continue
            if math.dist(candidate['ball_center_px'],[measured['x'],measured['y']])>10*scale:continue
            fs=candidate['evidence_frames'];split=candidate['leg_sizes'][0]
            before=[track[k] for k in fs[:split]];after=[track[k] for k in fs[split:]]
            tier=support_confidence_tier(before,after,weak_floor,anchor_conf)
            if tier is None:continue
            found.append(dict(type='bounce',frame=f,frame_exact=candidate['frame_exact'],t=candidate['t'],
                source='occluded_partial_floor',image_xy=candidate['ball_center_px'],
                scene_id=span.get('scene_id',0),ground_contact='unconfirmed',
                ground_evidence='measured_curved_flight_impulse',occluded=True,
                occluded_partial=True,review_only=True,needs_review=True,support_tier=tier,
                evidence_frames=fs,contact_interval_frames=[fs[split-1],fs[split]],
                fit_residual_px=candidate['fit_residual_px'],score=candidate['strength']))
    selected=[]
    for e in sorted(found,key=lambda e:e['score'],reverse=True):
        if any(abs(e['frame_exact']-p['frame_exact'])<=2 and math.dist(e['image_xy'],p['image_xy'])<=15*scale for p in selected):continue
        selected.append(e)
    return sorted(selected,key=lambda e:e['frame_exact'])


def occlusion_context(event, poses, scale):
    """Loose boxes only establish possible occlusion; never prove a floor hit."""
    point=event['image_xy']
    return any((box[2]-box[0])>0 and (box[3]-box[1])>=20*scale and
               box[0]-.15*(box[2]-box[0])<=point[0]<=box[2]+.15*(box[2]-box[0]) and
               box[1]<=point[1]<=box[3]+.15*(box[3]-box[1]) for box,_,_ in poses)


def public_occluded_markers(result, published=()):
    """Review-only markers, including explicit hand ambiguity, without IN/OUT."""
    candidates=result.get('retained',[])+[e for e in result.get('deferred',[])
                if e.get('occlusion_review') and e.get('review_reason')=='occluded_hand_or_paddle']
    markers=[]
    published=list(published)
    for e in candidates:
        if not e.get('occluded') or e.get('source') not in ('occluded_gap_floor','occluded_partial_floor','occluded_curved_floor') or e.get('image_xy') is None:continue
        if any(abs(p['frame_exact']-e['frame_exact'])<=3 and p.get('image_xy') is not None
               and math.dist(p['image_xy'],e['image_xy'])<30 for p in published+markers):continue
        markers.append(dict(type='bounce',frame=e['frame'],frame_exact=e['frame_exact'],t=e['t'],
                            image_xy=e['image_xy'],scene_id=e.get('scene_id'),source=e['source'],
                            verdict='REVIEW',ground_contact='unconfirmed',estimated=True,needs_review=True,
                            review_only=True,occluded=True,result_kind='occluded_contact_estimate',
                            contact_interval_frames=e['contact_interval_frames'],evidence_frames=e['evidence_frames'],
                            rule_reason='occluded_contact',review_reason=e.get('review_reason','occluded_contact_estimate')))
    return sorted(markers,key=lambda e:e['frame_exact'])
