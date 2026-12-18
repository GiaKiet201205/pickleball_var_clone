"""Verified floor-contact calls: overhead full court and perspective near half."""
import bisect
import cv2
import numpy as np
from .court import CourtHomography,COURT_W,COURT_L,NET_Y,NVZ_Y0,line_call
from .court_detection import DetectedCourt,detect_court_from_lines,detect_top_court
from .rally_rules import landing_rule
from .ground_contact import ball_hidden_by_person
from .camera_background import BackgroundAnchor


_UNSET=object()


class NearCourtTracker:
    def __init__(self,fps,manual=None,view='side',full_court=False,stabilize=False,background_hold=False,paint_refine=False):
        self.interval=max(5,round(fps*.5))
        self.manual=manual
        self.history={}
        self.current=None
        self.last_good=None
        self.previous=None
        self.last_refresh=-self.interval
        self.view=view
        self.scope='full' if full_court or view in ('top','topdown') else 'near'
        self.stabilize=bool(stabilize and view=='side')
        self._samples=[]
        self._pending_samples=[]
        self.provisional=None
        self._anchor=None
        self._stable_corners=None
        self._geometry_epoch=0
        self.stability_state='acquiring' if self.stabilize else 'legacy'
        self.rejected_updates=0
        self.background=BackgroundAnchor() if background_hold and self.stabilize else None
        self.paint_refine=paint_refine
        self._weak_paint=0
        self._replacement_samples=[]

    def reset_geometry(self):
        """Clear the lock at a scene/seek boundary, but retain historical snapshots."""
        self.current=None
        self.last_good=None
        self.last_refresh=-self.interval
        self._samples=[]
        self._pending_samples=[]
        self.provisional=None
        self._anchor=None
        self._stable_corners=None
        self._geometry_epoch+=1
        self.stability_state='acquiring' if self.stabilize else 'legacy'
        if self.background is not None:self.background.reset()
        self._weak_paint=0;self._replacement_samples=[]

    def _anchor_paint_support(self, frame):
        """Check the near painted lines locally, not an arbitrary new quadrilateral."""
        if self._stable_corners is None:return False
        scale=min(1.,800/frame.shape[1])
        image=cv2.resize(frame,None,fx=scale,fy=scale) if scale<1 else frame
        hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        contrast=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,np.ones((15,15),np.uint8))
        paint=cv2.inRange(hsv,(0,0,130),(179,110,255))
        paint[contrast<8]=0
        paint=cv2.dilate(paint,np.ones((5,5),np.uint8))
        model=DetectedCourt(self._stable_corners*scale,.65,{},4.)
        H=model.projection()
        segments=[([0,0],[COURT_W,0]),([0,NVZ_Y0],[COURT_W,NVZ_Y0]),
                  ([0,0],[0,NVZ_Y0]),([COURT_W,0],[COURT_W,NVZ_Y0]),
                  ([COURT_W/2,0],[COURT_W/2,NVZ_Y0])]
        scores=[]
        h,w=paint.shape
        for a,b in segments:
            ends=H.court_to_image([a,b])
            if not np.isfinite(ends).all():return False
            points=np.rint(np.linspace(*ends,100)).astype(int)
            valid=(points[:,0]>=0)&(points[:,0]<w)&(points[:,1]>=0)&(points[:,1]<h)
            if valid.mean()<.9:return False
            q=points[valid]
            scores.append(float(np.count_nonzero(paint[q[:,1],q[:,0]])/len(q)))
        return min(scores[:2])>=.45 and sum(v>=.45 for v in scores[2:])>=2 and np.mean(scores)>=.50

    def _stabilize_detection(self, detected, frame, f, local_verified=False):
        # Pixel thresholds scale with resolution. Limit total movement relative
        # to the acquired reference; a persistent wrong line must not walk the
        # lock across the court. Intended for a fixed baseline camera.
        diag=float(np.hypot(*frame.shape[:2]))
        self.provisional=None
        self._pending_samples=[(k,p) for k,p in self._pending_samples if f-k<=6*self.interval][-12:]
        if detected is None or detected.supports.get('side_on'):
            self.stability_state='missing'
            return None
        corners=np.asarray(detected.corners,np.float32)
        if (corners.shape!=(4,2) or not np.isfinite(corners).all()
                or not cv2.isContourConvex(corners) or abs(cv2.contourArea(corners))<.01*frame.shape[0]*frame.shape[1]):
            self.stability_state='rejected'
            self.rejected_updates+=1
            return None
        scorer=None
        previous_corners=self._stable_corners.copy() if self._stable_corners is not None else None
        previous_anchor=self._anchor.copy() if self._anchor is not None else None
        if self.paint_refine and not local_verified:
            from .court_alignment import CourtPaintScore
            scorer=CourtPaintScore(frame)
            corners,paint_score=scorer.refine(corners)
            if self._anchor is None and paint_score<.55:
                self.stability_state='acquiring'
                return None
            if self._stable_corners is not None:
                previous_score=scorer.score(self._stable_corners)
                self._weak_paint=self._weak_paint+1 if previous_score<.55 else 0
                if paint_score>=.75 and paint_score>previous_score+.10:
                    self._replacement_samples.append(corners.copy())
                    self._replacement_samples=self._replacement_samples[-3:]
                    if self._weak_paint>=3 and len(self._replacement_samples)==3 and all(
                            np.linalg.norm(p-corners,axis=1).max()<.015*diag for p in self._replacement_samples):
                        self._anchor=corners.copy();self._stable_corners=corners.copy();self._samples=[corners.copy()]
                        self._weak_paint=0;self._replacement_samples=[]
                else:self._replacement_samples=[]
        def delta(a,b):
            return float(np.linalg.norm(a-b,axis=1).max())
        if self._anchor is None:
            self.provisional=detected
            self._pending_samples.append((f,corners.copy()))
            # Pick a mutually consistent cluster of three within a bounded
            # window; a missed refresh no longer destroys earlier evidence.
            points=[p for _,p in self._pending_samples]
            from itertools import combinations
            groups=[g for g in combinations(points,3) if
                    all(delta(a,b)<=.015*diag for a,b in combinations(g,2))]
            if not groups:
                self.stability_state='acquiring'
                return None
            group=min(groups,key=lambda g:(-sum(scorer.score(p) for p in g) if scorer else 0.,
                                          sum(delta(a,b) for a,b in combinations(g,2))))
            self._samples=list(group)
            self._anchor=np.median(self._samples,axis=0).astype(np.float32)
            self._pending_samples=[]
            self.provisional=None
            self._stable_corners=self._anchor.copy()
        else:
            if delta(corners,self._anchor)>.020*diag or delta(corners,self._stable_corners)>.012*diag:
                self.stability_state='rejected'
                self.rejected_updates+=1
                return None
            if not local_verified:
                self._samples=(self._samples+[corners.copy()])[-5:]
            median=np.median(self._samples,axis=0).astype(np.float32)
            if delta(median,self._stable_corners)>.0025*diag:
                self._stable_corners=(.75*self._stable_corners+.25*median).astype(np.float32)
        if scorer is not None:
            refined,score=scorer.refine(self._stable_corners)
            if score>scorer.score(self._stable_corners)+.008:
                self._stable_corners=refined;self._anchor=refined.copy();self._samples=[refined.copy()]
            if previous_corners is not None and scorer.score(self._stable_corners)<scorer.score(previous_corners)+.008:
                self._stable_corners=previous_corners;self._anchor=previous_anchor
        self.stability_state='locked'
        spread=max(delta(p,self._stable_corners) for p in self._samples)
        residual=delta(corners,self._stable_corners)
        return DetectedCourt(self._stable_corners.copy(),detected.quality,dict(detected.supports),
                             max(float(detected.pixel_uncertainty),spread,residual))

    def update(self,f,frame,detected=_UNSET,local_verified=False):
        small=cv2.cvtColor(cv2.resize(frame,(64,36)),cv2.COLOR_BGR2GRAY)
        cut=self.previous is not None and np.abs(small.astype(float)-self.previous).mean()>25
        self.previous=small.astype(float)
        changed=False
        if cut and self.stabilize:
            self.reset_geometry()
            self.manual=None
        if cut or f-self.last_refresh>=self.interval:
            if detected is _UNSET:detected=(detect_top_court(frame) if self.view in ('top','topdown') else detect_court_from_lines(frame))
            previous=self.current
            background=None
            lateral=detected is not None and detected.supports.get('side_on')
            if lateral and self.background is not None:
                self.reset_geometry();previous=None
            if self.background is not None and not local_verified and not cut and not lateral and self._stable_corners is not None:
                background=self.background.verify(frame)
                if background.get('verified') and background.get('moved'):
                    # Transform relative to the fixed reference, never integrate
                    # successive translations and accumulate camera drift.
                    corners=np.asarray(background['corners'],np.float32)
                    self._anchor=corners.copy();self._stable_corners=corners.copy()
                    self._samples=[corners.copy()]
                elif background.get('reason')=='camera_moved_too_far':
                    self.reset_geometry();previous=None
            if self.stabilize:
                detected=self._stabilize_detection(detected,frame,f,local_verified=local_verified)
            self.current=None
            if detected is None and not cut and not lateral and previous is not None and self.last_good is not None and f-self.last_good<=self.interval*1.5:
                self.current=dict(previous,geometry_held=True)
            if (detected is None and not cut and not lateral and self.stabilize and self._stable_corners is not None
                    and self.last_good is not None and f-self.last_good<=6*self.interval
                    and self._anchor_paint_support(frame)):
                # Locally supported reference can be displayed longer than a
                # blind hold. It remains review-only for adjudication.
                held=DetectedCourt(self._stable_corners.copy(),.65,{},8.)
                H=held.projection()
                self.current={'H':H.H.tolist(),'corners':held.corners.tolist(),
                              'corner_scope':'full',
                              'quality':held.quality,'scope':self.scope,'view':self.view,
                              'orientation':'baseline','source':'automatic_white_lines',
                              'uncertainty_m':max(.10,H.meta['uncertainty_m']),
                              'fit_rms_cm':None,'geometry_stabilized':True,
                              'geometry_epoch':self._geometry_epoch,'geometry_held':True,
                              'paint_rechecked':True}
                self.stability_state='paint_supported_hold'
            if (detected is None and not cut and not lateral and self.background is not None
                    and background is not None and background.get('verified')
                    and self._stable_corners is not None):
                held=DetectedCourt(np.asarray(background['corners'],np.float32),.65,{},
                                   max(4.,background['residual_px']*3))
                H=held.projection()
                self.current=dict(H=H.H.tolist(),corners=held.corners.tolist(),quality=.65,
                    corner_scope='full',
                    scope=self.scope,view=self.view,orientation='baseline',source='background_verified_hold',
                    uncertainty_m=max(.10,H.meta['uncertainty_m']),fit_rms_cm=None,
                    geometry_stabilized=True,geometry_epoch=self._geometry_epoch,
                    geometry_held=True,background_verified=True,background_motion=background,
                    needs_review=True)
                self.stability_state='background_motion_hold' if background['moved'] else 'background_static_hold'
            if detected is not None:
                projection=detected.projection()
                if self.manual is not None and not cut:
                    manual_corners=self.manual.court_to_image([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
                    if np.linalg.norm(manual_corners-detected.corners,axis=1).mean()<max(2.,detected.pixel_uncertainty):
                        projection=self.manual
                self.last_good=f
                automatic=projection is not self.manual
                self.current={'H':projection.H.tolist(),'corners':detected.corners.tolist(),
                              'corner_scope':'full',
                              'quality':detected.quality,'scope':self.scope,'view':self.view,'orientation':'side_on' if detected.supports.get('side_on') else 'baseline',
                              'source':'automatic_white_lines' if automatic else 'confirmed_calibration',
                              'pixel_uncertainty_px':float(detected.pixel_uncertainty),
                              'uncertainty_m':max(projection.meta.get('uncertainty_m',.02),detected.projection().meta['uncertainty_m']),
                              'fit_rms_cm':projection.meta.get('rms_cm')}
                if self.stabilize:
                    self.current.update(geometry_stabilized=True,geometry_epoch=self._geometry_epoch)
                if self.background is not None and not local_verified:
                    self.background.set_reference(frame,detected.corners)
            if cut:
                self.manual=None
                if self.current is None:self.last_good=None
            if self.current is not None:self.current['image_scale']=max(frame.shape[:2])/1280.
            self.history[f]=self.current
            self.last_refresh=f
            changed=True
        return self.current,changed

    def status(self):
        name='toàn sân' if self.scope=='full' else 'nửa sân gần camera'
        return {'ready':self.current is not None and not (self.stabilize and self.current.get('geometry_held')),'scope':self.scope,
                'stability':self.stability_state,'rejected_updates':self.rejected_updates,
                'source':self.current['source'] if self.current else None,
                'message':(f'Đang bám đường biên {name}' if self.stabilize and self.current and self.current.get('geometry_held') else
                           f'Đã đọc {name}; tự động phân tích điểm nảy và IN/OUT' if self.current else f'Chưa xác định rõ đường biên {name}')}


def mark_side_net_contacts(events, ball, projections, fps):
    """Conservative side-view net-contact annotation from measured flight points.

    Only the near-half court and a bounce inside the court-side window are
    considered.  This never changes top/down camera calls.
    """
    if not projections or not ball:
        return events
    snapshots={int(k):v for k,v in projections.items()}
    measured=[p for p in ball if p.get('state') in ('det','interp') and p.get('x') is not None]
    result=[]
    for original in events:
        event=dict(original)
        if event.get('type')!='bounce' or event.get('net_contact'):
            result.append(event);continue
        f=float(event.get('frame_exact',event.get('frame',0)))
        keys=sorted(snapshots)
        index=bisect.bisect_right(keys,f)-1
        snapshot=snapshots[keys[index]] if index>=0 and f-keys[index]<=fps else None
        if snapshot is None or snapshot.get('view')!='side' or snapshot.get('scope','near')=='full':
            result.append(event);continue
        h=CourtHomography(snapshot['H'])
        net=h.court_to_image([[0,NET_Y],[COURT_W,NET_Y]])
        a,b=net
        length=max(1.,float(np.linalg.norm(b-a)))
        nearby=[]
        for point in measured:
            if abs(float(point['f'])-f)<=max(4,round(fps*.35)):
                px,py=float(point['x']),float(point['y'])
                t=float(np.dot([px-a[0],py-a[1]],b-a)/max(1.,np.dot(b-a,b-a)))
                distance=float(np.linalg.norm([px-a[0],py-a[1]]-t*(b-a))) if 0<=t<=1 else np.inf
                if np.isfinite(distance) and distance<=18:
                    xy=h.image_to_court([[px,py]])[0]
                    if np.isfinite(xy).all() and abs(float(xy[1])-NET_Y)<=.55:
                        nearby.append(point)
        if len(nearby)>=2:
            event['net_contact']=True
        result.append(event)
    return result


def verified_buffered_boundary(item,reason,uncertainty,radius,close_band,point_policy=False):
    """Conservative side-view floor call; no binary label for ambiguous evidence."""
    if item.get('ground_contact') not in ('confirmed','estimated') or item.get('net_contact'):
        return None,'ground_unconfirmed_or_net_contact'
    # A far-court projection can have a wider error band yet still be
    # decisive well away from the boundary. Keep the stricter band, not
    # a universal 20 cm rejection regardless of actual landing distance.
    if reason=='weak_projection_precision' and float(uncertainty)<=.35:
        uncertainty=float(uncertainty)*1.5
    elif reason not in (None,'serve_target_unknown','close_to_line_or_scope_boundary'):
        return None,reason
    if item.get('ground_evidence') in ('trajectory_only','near_racket_contact','racket_turn','airborne_near_player','separated_shadow'):
        return None,'ground_unconfirmed'
    distance=float(item.get('signed_dist_m',float('nan')))
    margin=max(float(uncertainty),float(close_band))
    if not np.isfinite(distance) or not np.isfinite(margin):
        return None,'invalid_projection'
    if item.get('ground_contact')=='estimated':
        fit=item.get('measured_fit') or item
        support=fit.get('support_frames') or []
        at=float(item.get('frame_exact',item.get('frame',-1)))
        try:
            residual=float(fit.get('fit_residual_px',float('inf')))
            mismatch=float(fit.get('leg_mismatch_px',float('inf')))
        except (TypeError,ValueError):
            return None,'insufficient_measured_contact'
        # A real measured approach and departure, not two extrapolated points.
        if (len(set(support))<6 or sum(f<at for f in set(support))<2 or sum(f>at for f in set(support))<2
                or not np.isfinite(residual) or not np.isfinite(mismatch)
                or residual>4. or mismatch>4.):
            return None,'insufficient_measured_contact'
    if point_policy:
        return ('IN' if distance>=-1e-6 else 'OUT'),None
    if distance+radius>margin:
        return 'IN',None
    # A small extra allowance for the physical ball and projected center.
    if distance+max(radius,.037)<-margin:
        return 'OUT',None
    return None,'close_to_boundary'


def apply_near_half_calls(events,players,projections,fps,cfg,automatic=False,image_scale=1.):
    if not projections:return events
    snapshots={int(k):v for k,v in projections.items()}
    keys=sorted(snapshots)
    player_keys=sorted(players)
    court_cfg=cfg['analyze']['court']
    calls=[]
    for event in events:
        if event['type']!='bounce':
            calls.append(event);continue
        item=dict(event)
        for key in ('verdict','court_xy','signed_dist_m','close_call','line_call_reason','line_call_status','rule','rule_reason'):
            item.pop(key,None)
        f=item['frame_exact']
        index=bisect.bisect_right(keys,f)-1
        snapshot=snapshots[keys[index]] if index>=0 and f-keys[index]<=max(5,round(fps)) else None
        if snapshot is None or not item.get('image_xy'):
            item.update(line_call_status='court_unavailable',needs_review=True)
            calls.append(item);continue
        if snapshot.get('geometry_stabilized') and snapshot.get('geometry_held'):
            item.update(line_call_status='camera_geometry_held',needs_review=True)
            calls.append(item);continue
        # A moving camera cannot use the previous half-second's court plane
        # unchanged at a disputed landing. Interpolate matched painted corners
        # only across fresh, consistent observations; refuse abrupt changes.
        if index+1<len(keys) and keys[index]<f<keys[index+1]:
            following=snapshots[keys[index+1]]
            if following and snapshot.get('corners') and following.get('corners') and keys[index+1]-keys[index]<=fps:
                if (snapshot.get('orientation')!=following.get('orientation')
                        or (snapshot.get('geometry_stabilized') and
                            (following.get('geometry_held') or snapshot.get('geometry_epoch')!=following.get('geometry_epoch')))):
                    item.update(line_call_status='camera_geometry_unstable',needs_review=True)
                    calls.append(item);continue
                a=np.asarray(snapshot['corners'],np.float32);b=np.asarray(following['corners'],np.float32)
                drift=float(np.linalg.norm(b-a,axis=1).mean())
                extent=max(1.,float(np.linalg.norm(np.ptp(a,axis=0))))
                if drift>extent*.035:
                    item.update(line_call_status='camera_geometry_unstable',needs_review=True)
                    calls.append(item);continue
                fraction=(f-keys[index])/(keys[index+1]-keys[index])
                corners=a+(b-a)*fraction
                target=np.float32([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
                both_manual=snapshot['source']==following['source']=='confirmed_calibration'
                if not both_manual:
                    snapshot=dict(snapshot,H=cv2.getPerspectiveTransform(corners,target).tolist(),
                                  source='automatic_white_lines',fit_rms_cm=None,
                                  pixel_uncertainty_px=max(snapshot.get('pixel_uncertainty_px',0.),following.get('pixel_uncertainty_px',0.)),
                                  uncertainty_m=max(snapshot.get('uncertainty_m',.06),following.get('uncertainty_m',.06)))
        # A homography can map the wall/poster to an apparent far OUT.
        # Reject the impossible floor location *before* line classification.
        if snapshot.get('view')=='side' and automatic:
            from .bounce_v81 import above_visible_floor
            if above_visible_floor(snapshot,item['image_xy'],image_scale):
                item.update(ground_contact='rejected',ground_evidence='above_floor_limit',
                            line_call_status='withheld',line_call_reason='above_floor_limit',
                            proposal_status='deferred',review_reason='above_floor_limit',needs_review=True)
                item.pop('spatial_verdict',None);item.pop('verified_boundary',None)
                calls.append(item);continue
        h=CourtHomography(snapshot['H'])
        xy=h.image_to_court([item['image_xy']])[0]
        if not np.isfinite(xy).all():
            item.update(line_call_status='invalid_projection',needs_review=True)
            calls.append(item);continue
        x,y=map(float,xy)
        uncertainty=max(.02,float(snapshot.get('uncertainty_m',.06)))
        pixel_error=float(item.get('image_uncertainty_px',0))
        if pixel_error>0:
            px,py=item['image_xy']
            neighbourhood=h.image_to_court([[px-pixel_error,py],[px+pixel_error,py],[px,py-pixel_error],[px,py+pixel_error]])
            uncertainty=max(uncertainty,float(np.linalg.norm(neighbourhood-xy,axis=1).max()))
        if snapshot.get('scope','near')=='near' and y>NET_Y+uncertainty:
            item.update(court_scope='far',line_call_status='outside_near_half')
            calls.append(item);continue
        item.update(court_scope='near' if y<=NET_Y else 'far',court_xy=[round(x,3),round(y,3)],
                    projection_source=snapshot['source'],uncertainty_m=round(uncertainty,3))
        reason='weak_projection_precision' if uncertainty>.20 else None
        if abs(x)>COURT_W*2 or y<-COURT_L/2:
            reason='outside_projection_range'
        # A 2D turn, even with all frames measured, is not ground proof.
        if item.get('ground_contact') not in (('confirmed','estimated') if automatic else ('confirmed',)):
            item.update(line_call_status='ground_unconfirmed',needs_review=True,
                        line_call_reason='uncertain_ground_contact')
            calls.append(item);continue
        fit_error=snapshot.get('fit_rms_cm')
        if fit_error is not None and (not np.isfinite(float(fit_error)) or float(fit_error)>court_cfg.get('max_calibration_rms_cm',4.)):
            reason='calibration_fit_error'
        # A ball changing direction high against a nearby player's body can
        # be a strike/occlusion; its image centre is not a ground contact.
        nearest=bisect.bisect_left(player_keys,round(f))
        options=[player_keys[i] for i in (nearest-1,nearest) if 0<=i<len(player_keys)]
        pk=min(options,key=lambda k:abs(k-f)) if options else None
        if item.get('ground_evidence')!='user_confirmed' and pk is not None and abs(pk-f)<=2:
            bx,by=item['image_xy']
            for p in players[pk]:
                if ball_hidden_by_person((bx,by),p['bbox'],p.get('kpts')):
                    reason='possible_airborne_or_player_contact';break
        # Only a verified ground contact footprint can extend beyond a point.
        # The apparent radius of an airborne ball cannot make a line call IN.
        radius=max(0.,float(item.get('contact_radius_m',0.)))
        info=line_call(xy,radius,max(court_cfg['close_band_m'],uncertainty))
        item.update(info)
        if automatic:item['spatial_verdict']=info['verdict']
        shot_kind=item.get('shot_kind') or ('rally' if automatic else 'unknown')
        legal=landing_rule(xy,shot_kind,item.get('target_half'),item.get('target_column'),uncertainty,radius)
        if automatic:
            nominal=landing_rule(xy,shot_kind,item.get('target_half'),item.get('target_column'),0,radius)
            if nominal['verdict']=='REVIEW':
                nominal=landing_rule(xy,'rally',uncertainty=0,contact_radius=radius)
                reason=reason or 'serve_target_unknown'
            if legal['verdict']=='REVIEW':reason=reason or legal['reason']
            legal=nominal
            hitter=item.get('hitter_court_xy')
            if (snapshot.get('view')!='side' and item.get('first_landing') and hitter is not None
                    and (hitter[1]<NET_Y)==(y<NET_Y) and legal['verdict']=='IN'):
                legal=dict(verdict='OUT',reason='ball_landed_on_hitter_side',rule='10.C.2')
            if snapshot.get('view')=='side' and item.get('net_contact'):
                legal=dict(verdict='OUT',reason='ball_contacted_net',rule='9.A')
                reason=None
        item.update(verdict=legal['verdict'],rule=legal['rule'],rule_reason=legal['reason'],
                    rule_scope='boundary_only' if shot_kind=='unknown' else 'serve_landing' if shot_kind=='serve' else 'rally_boundary')
        if legal['verdict']=='REVIEW':reason=legal['reason']
        if snapshot.get('view')!='side' and (info['close_call'] or abs(y-NET_Y)<uncertainty):
            reason=reason or 'close_to_line_or_scope_boundary'
        item['line_call_status']='estimated' if snapshot['source']=='automatic_white_lines' else 'calibrated'
        item['line_call_confidence']='estimated' if snapshot['source']=='automatic_white_lines' else 'calibrated'
        if automatic and snapshot.get('view')=='side' and cfg['analyze'].get('buffered_verified_calls',False):
            # The on-screen binary label is a floor-boundary estimate, not a
            # guessed rally fault or an airborne crossing. Respect uncertainty.
            verdict,blocked=verified_buffered_boundary(item,reason,uncertainty,radius,court_cfg['close_band_m'],
                point_policy=cfg['analyze'].get('contact_bounds_policy',False))
            if verdict is None:
                item.pop('verdict',None);item.pop('spatial_verdict',None)
                item.update(needs_review=True,line_call_status='withheld',line_call_reason=blocked)
            else:
                item.update(verdict=verdict,spatial_verdict=verdict,rule='boundary_only',
                            rule_reason='inside_court' if verdict=='IN' else 'outside_court',
                            line_call_status='estimated',needs_review=True,verified_boundary=True)
                item.pop('line_call_reason',None)
        elif automatic and snapshot.get('view')=='side':
            if item.get('net_contact'):
                verdict='OUT';rule='9.A';rule_reason='ball_contacted_net'
            elif info['signed_dist_m'] + radius >= 0:
                verdict='IN';rule='8.B';rule_reason='inside_court'
            else:
                verdict='OUT';rule='boundary_only';rule_reason='outside_court'
            item.update(verdict=verdict,spatial_verdict=verdict,rule=rule,
                        rule_reason=rule_reason,needs_review=False)
            item.pop('line_call_reason',None)
        elif item.get('ground_contact')=='rejected':
            item.pop('verdict',None)
        elif reason:
            item.update(needs_review=True,line_call_reason=reason)
            if not automatic or snapshot.get('view')=='side':item['verdict']='REVIEW'
            if automatic and snapshot.get('view')=='side':item['spatial_verdict']='REVIEW'
        else:
            item['needs_review']=automatic and (item.get('ground_contact')=='estimated' or bool(item.get('serve_inferred')))
        calls.append(item)
    return calls
