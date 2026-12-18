"""Publication gate for single-camera sequential VAR, separate from ball tracking.

A projected court coordinate or a kink alone is not evidence of floor contact.
Continuous measured motion, or an explicitly tagged short-gap estimate from
two measured legs, must pass independent pose/context checks before display.
"""
import numpy as np

GROUND_PUBLICATION_EVIDENCE=frozenset(('measured_shadow_contact','continuous_measured_rebound',
                                      'bounded_gap_rebound'))


def ground_publication_evidence(event, ball, players, fps, scale=1., visual_samples=None):
    """Return (evidence, rejection_reason). No extrapolated/occluded calls."""
    if (event.get('ground_contact') not in ('confirmed', 'estimated')
            or event.get('net_contact') or event.get('occluded')
            or event.get('marker_only') or event.get('short_exit_estimate')):
        return None, 'ground_unconfirmed'
    if event.get('verified_boundary') is not True:
        return None, 'boundary_unverified'
    f = float(event.get('ground_frame', event['frame_exact']))
    xy = np.asarray(event['image_xy'], float)
    if not np.isfinite(f) or xy.shape != (2,) or not np.isfinite(xy).all():
        return None, 'invalid_contact'
    if event.get('source') in ('bracketed_side_floor','fitted_side_floor','curved_side_floor'):
        from .short_gap_contact import fit_short_gap
        fit=fit_short_gap(ball,f,fps,scale)
        if fit is not None:
            if np.linalg.norm(xy-np.asarray(fit['center_image_xy']))>3*scale:
                return None,'inconsistent_rebound_location'
            court_xy=event.get('court_xy')
            from .court import COURT_W,COURT_L
            if (court_xy is None or len(court_xy)!=2 or not np.isfinite(court_xy).all()
                    or not (-2<=court_xy[0]<=COURT_W+2 and -2<=court_xy[1]<=COURT_L+2)):
                return None,'gap_floor_context_unknown'
            if court_xy[1]>COURT_L:
                return None,'far_out_requires_shadow'
            # This is an estimated intersection inside an observed hole,
            # not a detector measurement at the contact frame. The caller
            # must still run exact-frame pose/racket validation.
            return 'bounded_gap_rebound',None
    window = max(3, round(fps*.10))
    points = sorted((p for p in ball if p.get('state') == 'det'
                     and abs(p['f']-f) <= window
                     and not p.get('display_recovered')), key=lambda p:p['f'])
    if not points:
        return None, 'contact_not_measured'
    nearest = min(points, key=lambda p:abs(p['f']-f))
    radius = nearest.get('display_radius_px') or nearest.get('radius_px') or scale
    loc = np.array([nearest['x'], nearest['y']])
    if abs(nearest['f']-f)>1.1 or np.linalg.norm(loc-xy)>max(5*scale, 2.5*radius):
        return None, 'contact_not_measured'
    before = [p for p in points if p['f'] < f-.01][-3:]
    after = [p for p in points if p['f'] > f+.01][:3]
    around = sorted({p['f']:p for p in before+[nearest]+after}.values(), key=lambda p:p['f'])
    if (len(before)<2 or len(after)<2 or len({p.get('seg') for p in around})!=1
            or max(np.diff([p['f'] for p in around]))>max(2, round(fps*.035))):
        return None, 'missing_measured_contact_legs'
    # Use actual source times if available; repeated timestamps/large gaps
    # are not safe evidence of a sudden physical velocity change.
    times = np.array([p.get('t', p['f']/fps) for p in around],float)
    if np.any(np.diff(times)<=0) or np.max(np.diff(times))>max(.05, 2.2/fps):
        return None, 'contact_timing_gap'

    travel_in=np.linalg.norm(loc-np.array([before[0]['x'],before[0]['y']]))
    travel_out=np.linalg.norm(loc-np.array([after[-1]['x'],after[-1]['y']]))
    if min(travel_in,travel_out)<max(1.3*scale,.55*radius):
        return None,'stationary_contact_candidate'
    # A genuine shrinking/separating ball-shadow pair is an independent
    # floor-level cue. A dark neighbouring patch or a motion kink is not.
    shadow = False
    if (event.get('ground_contact')=='confirmed'
            and event.get('ground_evidence')=='shadow_convergence' and visual_samples):
        from .ground_contact import shadow_contact_evidence
        k=nearest['f']
        for delta in sorted({1, max(2, round(fps*.07))}):
            if shadow_contact_evidence([visual_samples.get(k-delta),visual_samples.get(k),
                                        visual_samples.get(k+delta)])=='confirmed':
                shadow=True
                break
    if shadow:
        return 'measured_shadow_contact', None

    # Require a close, observed downward-to-upward rebound. Fit each leg
    # independently and require them to meet at the claimed contact, rather
    # than promoting a distant turn or forward-only trajectory slowdown.
    if len(before)<3 or len(after)<3:
        return None, 'insufficient_rebound_samples'
    def leg(samples):
        t=np.asarray([(p['f']-f) for p in samples],float)
        v=np.asarray([[p['x'],p['y']] for p in samples],float)
        fit=np.polyfit(t,v,1)
        residual=float(np.max(np.linalg.norm(v-(t[:,None]*fit[0]+fit[1]),axis=1)))
        return fit[0],fit[1],residual
    vin,a,ra=leg(before);vout,b,rb=leg(after)
    speed=float(np.linalg.norm(vin))
    # Scale thresholds in source pixels; tiny far balls need smaller
    # absolute displacement, not a near-court minimum velocity.
    vertical=max(.45*scale, .12*radius)
    impulse=float(vin[1]-vout[1])
    ordinary=vin[1]>=vertical and vout[1]<=-vertical
    perspective=(not ordinary and event.get('source') in ('fitted_side_floor','curved_side_floor')
                 and event.get('measured_fit') is not None)
    required=max(2.5*vertical,.25*speed) if perspective else 2.5*vertical
    if impulse<required or not (ordinary or perspective):
        return None, 'no_observed_floor_rebound'
    if abs(vout[0]-vin[0])>max(2*scale,.50*speed):
        return None, 'lateral_stroke_or_track_switch'
    if max(ra,rb)>max(1.8*scale,.35*radius) or max(np.linalg.norm(a-b),np.linalg.norm((a+b)/2-xy))>max(3*scale,1.25*radius):
        return None, 'inconsistent_rebound_location'
    # Short legs have subpixel jitter: include their measured fit uncertainty.
    velocity_slack=max(.35*scale,2*(ra+rb))
    if ordinary and abs(vout[1])>max(2*scale,1.45*vin[1])+velocity_slack:
        return None, 'powered_rebound'
    if perspective:
        t=np.asarray([p['f']-f for p in around],float)
        values=np.asarray([[p['x'],p['y']] for p in around],float)
        smooth=np.column_stack([np.polyval(np.polyfit(t,values[:,k],2),t) for k in (0,1)])
        smooth_error=float(np.mean(np.sum((values-smooth)**2,axis=1)))
        if smooth_error<=1.4*max(ra,rb)**2+.12*scale**2:
            return None,'no_observed_floor_rebound'
        # Image-y includes motion along the floor. Keep rear/side OUTs
        # conservative unless independent shadow evidence has already passed.
        xy_court=event.get('court_xy')
        from .court import COURT_W,COURT_L
        if (event.get('verdict')!='IN' or xy_court is None or len(xy_court)!=2
                or not (0<=xy_court[0]<=COURT_W and 0<=xy_court[1]<=COURT_L)):
            return None,'perspective_out_requires_shadow'
    if min(before[-1]['f']-before[0]['f'], after[-1]['f']-after[0]['f'])<2:
        return None, 'insufficient_rebound_samples'
    # Red calls deserve the stricter policy. A wall/paddle bounce behind the
    # far baseline can have exactly this 2D shape; require independent floor
    # evidence there, and around people where a low stroke is plausible.
    if event.get('verdict')=='OUT':
        court_xy=event.get('court_xy')
        if court_xy is None:
            return None, 'out_floor_context_unknown'
        from .court import COURT_L
        if court_xy[1]>COURT_L:
            return None, 'far_out_requires_shadow'
        for k,people in players.items():
            if abs(int(k)-f)>max(2,round(fps*.05)):
                continue
            for p in people:
                box=p.get('bbox')
                if box is None:continue
                x1,y1,x2,y2=box;h=max(1.,y2-y1)
                if (x1-.45*h<=xy[0]<=x2+.45*h
                        and y1-.15*h<=xy[1]<=y2-.10*h):
                    return None, 'out_near_player_requires_shadow'
    return 'continuous_measured_rebound', None


def check_buffered_call(event, ball, players, fps, scale, visual_samples, contact_guard, events, spans):
    """Fail closed on unavailable pose checks; preserve the diagnostic reason."""
    evidence,reason=ground_publication_evidence(event,ball,players,fps,scale,visual_samples)
    if reason:
        return None,reason
    if contact_guard is None:
        return None,'ground_pose_unavailable'
    reason=contact_guard(event,players,ball,events,spans)
    if reason:
        return None,reason
    return evidence,None
