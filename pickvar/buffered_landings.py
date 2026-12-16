"""Reconcile settled buffered line calls with final paint estimates.

The final pass may omit a previously published, evidence-backed bounce.
Omission is not a contradictory observation. Preserve the settled call,
merge matching final evidence, and record explicit corrections or racket vetoes.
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


def _racket_rejection(a, rejected, fps, scale, strict=False):
    # Keep this stricter than the ordinary matching gate: a real bounce
    # immediately before a low volley must not be withdrawn as that volley.
    from .buffered_contact_guard import explicit_racket_reason, explicit_floor_rejection
    reason=rejected.get('review_reason')
    strict_floor_veto=strict and reason in ('no_observed_floor_rebound','powered_rebound',
        'lateral_stroke_or_track_switch','inconsistent_rebound_location','far_out_requires_shadow',
        'out_near_player_requires_shadow','perspective_out_requires_shadow','paint_boundary_disagrees')
    if (rejected.get('proposal_status')!='deferred'
            or not (explicit_racket_reason(reason) or explicit_floor_rejection(reason) or strict_floor_veto)
            or a.get('scene_id')!=rejected.get('scene_id')):
        return False
    f, xy = _impact_frame(rejected), _point(rejected)
    if f is None or xy is None:
        return False
    return (abs(_impact_frame(a)-f)<=max(1.,fps*.033)
            and math.dist(_point(a),xy)<=max(6.,15.*scale))


def final_verified_candidates(verified, paint, fps, image_scale=1.):
    """Use final paint as a second spatial check, never as contact evidence.

    Only a tightly matching, independently proved bounce can use a paint
    proxy. Contradictory measured line geometry is withheld, not guessed.
    """
    result=[];rejected=[]
    for e in verified:
        if e.get('ground_publication_evidence') not in ('measured_shadow_contact','continuous_measured_rebound'):
            continue
        if _point(e) is None or _impact_frame(e) is None:continue
        peers=[p for p in paint if p.get('verdict') in ('IN','OUT') and p.get('scene_id')==e.get('scene_id')
               and p.get('result_kind')=='single_camera_estimate' and _impact_frame(p) is not None
               and _point(p) is not None
               and abs(_impact_frame(p)-_impact_frame(e))<=max(1.,fps*.033)
               and math.dist(_point(p),_point(e))<=max(5.,6.*image_scale)]
        if any(p['verdict']!=e['verdict'] for p in peers):
            rejected.append(dict(e,proposal_status='deferred',review_reason='paint_boundary_disagrees'))
            continue
        item=dict(e,result_kind='single_camera_estimate',decision_code=1 if e['verdict']=='IN' else 2)
        if peers:
            p=min(peers,key=lambda p:math.dist(_point(p),_point(e)))
            item.update(image_xy=p['image_xy'],contact_method=p.get('contact_method'),
                        decision_method=p.get('decision_method'),paint_edges=p.get('paint_edges',[]))
        result.append(item)
    return result,rejected


def reconcile_buffered_landings(settled, final, fps, frame_times=None, *,
                                rejected=(), buffered_rejected=(), image_scale=1., require_ground_proof=False):
    fps=max(1.,float(fps))
    frame_times=frame_times or {}
    def proved(e):
        return not require_ground_proof or e.get('ground_publication_evidence') in (
            'measured_shadow_contact','continuous_measured_rebound')
    published=[_normalize(e,fps,frame_times,'settled_buffer') for e in settled if _eligible(e,True) and proved(e)]
    reviewed=[]
    blocked_final=[]
    for e in final:
        if not _eligible(e,False) or not proved(e):
            continue
        normalized=_normalize(e,fps,frame_times,'final_paint')
        # A previously inspected racket contact must not be recreated just
        # because the paint/localization stage finds an in-court pixel.
        # Independent confirmed ground evidence can supersede a pose veto.
        from .buffered_contact_guard import explicit_floor_rejection
        veto=next((b for b in list(buffered_rejected)+[q for q in rejected if require_ground_proof or explicit_floor_rejection(q.get('review_reason'))]
                   if _racket_rejection(normalized,b,fps,image_scale,require_ground_proof)),None)
        if veto is not None and (require_ground_proof or e.get('ground_contact')!='confirmed' or explicit_floor_rejection(veto.get('review_reason'))):
            blocked_final.append(dict(frame=normalized['ground_frame'],time=normalized['ground_time'],reason=veto['review_reason']))
        else:
            reviewed.append(normalized)
    # One-to-one association, with both space and impact time and the scene.
    vetoes={i:e for i,a in enumerate(published)
            if (e:=next((q for q in rejected if _racket_rejection(a,q,fps,image_scale,require_ground_proof)),None)) is not None}
    pairs=[]
    for i,a in enumerate(published):
        for j,b in enumerate(reviewed):
            # A loose floor association can match a different, real bounce
            # just after a rejected stroke. Do not move that bounce back in
            # time to the racket event.
            if i in vetoes and not _racket_rejection(b,vetoes[i],fps,image_scale,require_ground_proof):
                continue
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
    withdrawals=[]
    for i,a in enumerate(published):
        if i not in matched:
            veto=vetoes.get(i)
            if veto is not None:
                withdrawals.append(dict(frame=a['ground_frame'],time=a['ground_time'],
                                        previous=a['verdict'],reason=veto['review_reason']))
            else:
                result.append(a)
            continue
        b=reviewed[matched[i]]
        if a['verdict']!=b['verdict']:
            corrections.append(dict(frame=a['ground_frame'],time=a['ground_time'],
                                    previous=a['verdict'],corrected=b['verdict']))
            result.append(dict(b,publication_source='final_correction'))
        elif i in vetoes:
            # A retained, tightly matching final observation is stronger than
            # omission, but never restore the suspect early display clock.
            result.append(dict(b,publication_source='final_paint'))
        else:
            # Preserve the original display clock; use final paint evidence.
            result.append(dict(b,ground_frame=a['ground_frame'],ground_time=a['ground_time'],
                               t=a['t'],publication_source='settled_and_final'))
    for j,b in enumerate(reviewed):
        if j not in used:
            result.append(b)
    result.sort(key=lambda e:(e['ground_time'],e['frame']))
    audit=dict(settled=len(published),final=len(reviewed),matched=len(matched),
               preserved=len(published)-len(matched)-len(withdrawals),added=len(reviewed)-len(used),
               corrections=corrections,withdrawn=withdrawals,blocked_final=blocked_final,published=len(result))
    return result,audit
