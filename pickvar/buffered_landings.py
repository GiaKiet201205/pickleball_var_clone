"""Reconcile settled buffered line calls with final paint estimates.

The final pass may omit a previously published, evidence-backed bounce.
Omission is not a contradictory observation. Preserve the settled call,
merge matching final evidence, and record explicit corrections.
"""
import math


def _number(value):
    try:
        value=float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _impact_frame(event):
    for key in ('ground_frame','frame_exact','frame'):
        value=_number(event.get(key))
        if value is not None:
            return value
    return None


def _point(event):
    xy=event.get('image_xy')
    if xy is None or len(xy)!=2:
        return None
    x,y=map(_number,xy)
    return (x,y) if x is not None and y is not None else None


def _eligible(event, settled):
    if (event.get('type')!='bounce' or event.get('verdict') not in ('IN','OUT')
            or event.get('ground_contact') not in ('confirmed','estimated')
            or event.get('net_contact') or event.get('occluded')
            or event.get('marker_only') or _impact_frame(event) is None
            or _point(event) is None):
        return False
    if settled:
        return event.get('event_status')=='settled' and event.get('verified_boundary') is True
    return (event.get('result_kind')=='single_camera_estimate'
            and event.get('decision_code')==(1 if event['verdict']=='IN' else 2))


def _normalize(event, fps, frame_times, origin):
    result=dict(event)
    f=_impact_frame(result)
    lo=math.floor(f)
    hi=math.ceil(f)
    a=_number(frame_times.get(lo))
    b=_number(frame_times.get(hi))
    if a is not None and b is not None:
        t=a+(b-a)*(f-lo)
    elif a is not None:
        t=a+(f-lo)/fps
    else:
        t=_number(result.get('ground_time'))
        if t is None:
            t=_number(result.get('t'))
        if t is None:
            t=f/fps
    result.update(ground_frame=f,ground_time=t,t=t,
                  result_kind='single_camera_estimate',
                  decision_code=1 if result['verdict']=='IN' else 2,
                  estimated=True,needs_review=True,review_only=True,
                  line_call_confidence='estimated',
                  publication_source=origin)
    return result


def _distance(a,b,fps):
    if a.get('scene_id')!=b.get('scene_id'):
        return None
    dt=abs(_impact_frame(a)-_impact_frame(b))
    # Distinct nearby bounces must remain distinct, especially confirmed ones.
    limit=max(2.,fps*.12)
    if a.get('ground_contact')==b.get('ground_contact')=='confirmed':
        limit=max(1.,fps*.06)
    if dt>limit:
        return None
    ax,ay=_point(a);bx,by=_point(b)
    dist=math.hypot(ax-bx,ay-by)
    motion=max(_number(a.get('impact_motion_px')) or 0.,_number(b.get('impact_motion_px')) or 0.)
    gate=max(12.,min(60.,motion))
    if dist>gate:
        return None
    return dt/limit+dist/gate


def reconcile_buffered_landings(settled, final, fps, frame_times=None):
    fps=max(1.,float(fps))
    frame_times=frame_times or {}
    published=[_normalize(e,fps,frame_times,'settled_buffer') for e in settled if _eligible(e,True)]
    reviewed=[_normalize(e,fps,frame_times,'final_paint') for e in final if _eligible(e,False)]
    # One-to-one association, with both space and impact time and the scene.
    pairs=[]
    for i,a in enumerate(published):
        for j,b in enumerate(reviewed):
            score=_distance(a,b,fps)
            if score is not None:
                pairs.append((score,i,j))
    matched={};used=set()
    for _,i,j in sorted(pairs):
        if i not in matched and j not in used:
            matched[i]=j
            used.add(j)
    result=[]
    corrections=[]
    for i,a in enumerate(published):
        if i not in matched:
            result.append(a)
            continue
        b=reviewed[matched[i]]
        if a['verdict']!=b['verdict']:
            corrections.append(dict(frame=a['ground_frame'],time=a['ground_time'],
                                    previous=a['verdict'],corrected=b['verdict']))
            result.append(dict(b,publication_source='final_correction'))
        else:
            # Preserve the original display clock; use final paint evidence.
            result.append(dict(b,ground_frame=a['ground_frame'],ground_time=a['ground_time'],
                               t=a['t'],publication_source='settled_and_final'))
    for j,b in enumerate(reviewed):
        if j not in used:
            result.append(b)
    result.sort(key=lambda e:(e['ground_time'],e['frame']))
    audit=dict(settled=len(published),final=len(reviewed),matched=len(matched),
               preserved=len(published)-len(matched),added=len(reviewed)-len(used),
               corrections=corrections,published=len(result))
    return result,audit
