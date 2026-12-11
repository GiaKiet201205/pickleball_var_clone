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
        for e in candidates:
            fs=e['evidence_frames'];split=bisect.bisect_right(fs,e['frame_exact'])
            if split<3 or len(fs)-split<3:continue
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
                        if sum(cv2.pointPolygonTest(outline,(float(p['x']),float(p['y'])),True)>=-20*scale for p in history)<2:continue
            # A rounded measured contact must agree with its observed center.
            measured=track.get(e['frame'])
            if measured is not None and measured.get('state')=='det' and math.dist(center,[measured['x'],measured['y']])>10*scale:continue
            fit=dict(center_image_xy=center,contact_frame=exact,support_frames=fs,
                     bracket_frames=[fs[split-1],fs[split]],fit_residual_px=e['fit_residual_px'],
                     leg_mismatch_px=0.,fit_kind=e['window_policy'])
            found.append(dict(type='bounce',frame=e['frame'],frame_exact=exact,t=e['t'],
                              source='measured_rally_floor',image_xy=center,scene_id=span.get('scene_id',0),
                              ground_contact='unconfirmed',ground_evidence='measured_flight_break',
                              evidence_frames=fs,measured_fit=fit,support_tier=tier,
                              review_only=True,needs_review=True,score=e['strength'],court_context_verified=context_verified))
    selected=[]
    for e in sorted(found,key=lambda e:e['score'],reverse=True):
        if any(abs(e['frame_exact']-p['frame_exact'])<=2 and math.dist(e['image_xy'],p['image_xy'])<=15*scale for p in selected):continue
        selected.append(e)
    return sorted(selected,key=lambda e:e['frame_exact'])
