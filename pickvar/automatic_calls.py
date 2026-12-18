"""Automatic, reviewable estimates; never turn every trajectory bend into a bounce."""
import bisect
import numpy as np
from .ground_contact import ball_hidden_by_person
from .court import CourtHomography, COURT_W, COURT_L, NET_Y


def curved_side_landings(ball,events,players,fps,motion_samples=None,perspective_recovery=False):
    """A shared ballistic curvature allows two outgoing observations to suffice.

    Four measured incoming points establish curvature before fitting a velocity
    impulse. This does not assume that an accelerating flight is a straight
    line, or wait for a third outgoing point that may follow the next stroke.
    """
    from .events import _time_axis
    points=[p for p in ball if p.get('state')=='det'];hits=[e for e in events if e['type']=='hit' and e.get('source')!='trajectory_inference']    
    keys=sorted(players);result=[]
    for i in range(3,len(points)-2):
        samples=points[i-3:i+3]
        if len({p['seg'] for p in samples})!=1:continue
        ts,_=_time_axis(samples,fps);ts-=ts[3]
        if np.any(np.diff(ts)<=0) or max(np.diff(ts))>fps*.3 or ts[-1]-ts[0]>fps*max(.95,6/fps):continue
        xy=np.asarray([[p['x'],p['y']] for p in samples],float)
        incoming=np.polyfit(ts[:4],xy[:4],2);accel,vin,origin=incoming
        outgoing=np.polyfit(ts[4:],xy[4:]-ts[4:,None]**2*accel,1);vout,target=outgoing
        delta=vin-vout;den=float(np.dot(delta,delta))
        if den<1e-6 or accel[1]<0:continue
        dt=-float(np.dot(origin-target,delta))/den
        if not -1e-6<=dt<=ts[4]+1e-6:continue
        dt=float(np.clip(dt,0,ts[4]))
        before=vin+2*accel*dt;after=vout+2*accel*dt;speed=float(np.linalg.norm(before))
        if speed<3 or (before[1]<1.5 and not perspective_recovery) or delta[1]<max(2,speed*.35) or abs(delta[0])>max(2,speed*.4):continue
        pin=origin+vin*dt+accel*dt**2;pout=target+vout*dt+accel*dt**2
        miss=float(np.linalg.norm(pin-pout))
        if miss>max(4.,speed*.35):continue
        fitted=np.vstack([np.polyval(incoming,ts[:4,None]),ts[4:,None]**2*accel+ts[4:,None]*vout+target])
        split_error=float(np.mean((xy-fitted)**2))
        if np.max(np.linalg.norm(xy-fitted,axis=1))>max(3.,speed*.15):continue
        smooth=np.column_stack([np.polyval(np.polyfit(ts,xy[:,k],2),ts) for k in (0,1)])
        smooth_error=float(np.mean((xy-smooth)**2))
        if smooth_error<split_error*1.5+1.:continue
        frame=float(np.interp(dt,ts,[p['f'] for p in samples]));t=float(samples[3].get('t',samples[3]['f']/fps)+dt/fps);point=(pin+pout)/2
        if motion_samples and samples[-1]['y']>=samples[-2]['y']:
            mkeys=sorted(motion_samples);at=bisect.bisect_right(mkeys,frame)
            if 0<at<len(mkeys):
                left,right=motion_samples[mkeys[at-1]],motion_samples[mkeys[at]]
                # A forward bounce changes the streak direction. Two clear,
                # unchanged streaks mean the outgoing leg has not begun yet.
                if left and right and abs(float(np.dot(left['axis'],right['axis'])))>.94:continue
        hit_window=max(1,round(fps*.033))/fps if perspective_recovery else .12
        if any(abs(e['t']-t)<=hit_window and np.linalg.norm(point-np.asarray(e.get('image_xy',point)))<max(20,speed*.5) for e in hits):continue
        nearby=keys[max(0,bisect.bisect_left(keys,frame)-1):bisect.bisect_right(keys,frame+1)]
        if any(ball_hidden_by_person(point,p['bbox'],p.get('kpts'))
               for key in nearby if abs(key-frame)<=2 for p in players[key]):continue
        result.append(dict(type='bounce',source='curved_side_floor',frame=round(frame),frame_exact=frame,t=t,
                           image_xy=point.tolist(),ground_frame=frame,ground_time=t,ground_contact='estimated',
                           ground_evidence='ballistic_velocity_impulse',image_uncertainty_px=miss/2,needs_review=True,confidence='low',floor_strength=float(delta[1]/speed),
                           measured_fit=dict(center_image_xy=point.tolist(),contact_frame=frame,
                               support_frames=[int(p['f']) for p in samples],
                               bracket_frames=[int(samples[3]['f']),int(samples[4]['f'])],
                               fit_residual_px=float(np.sqrt(np.mean(np.sum((xy-fitted)**2,axis=1)))),leg_mismatch_px=miss)))
    return result


def fitted_side_landings(ball,events,players,fps,motion_samples=None,small_ball_recovery=False,perspective_recovery=False,image_scale=1.):
    """Fit a floor impulse between received frames, including forward bounces.

    The contact need not coincide with a sampled image-y maximum. Both legs
    must be measured and meet between their observations; a smooth flight,
    unsupported gap, torso overlap or nearby racket turn cannot confirm it.
    """
    from .events import _time_axis
    points=[p for p in ball if p.get('state')=='det']
    hits=[e for e in events if e['type']=='hit' and e.get('source')!='trajectory_inference'];keys=sorted(players);result=[]
    for count in ((4,3,2) if perspective_recovery else (3,2)):
        for i in range(count-1,len(points)-count):
            samples=points[i-count+1:i+count+1]
            if len({p['seg'] for p in samples})!=1:continue
            ts,_=_time_axis(samples,fps);ts=ts-ts[count-1]
            if np.any(np.diff(ts)<=0) or max(np.diff(ts))>fps*.30 or ts[-1]-ts[0]>fps*max(.95,6/fps):continue
            xy=np.asarray([[p['x'],p['y']] for p in samples],float)
            a=np.polyfit(ts[:count],xy[:count],1);b=np.polyfit(ts[count:],xy[count:],1)
            vin,vout=a[0],b[0];speed=float(np.linalg.norm(vin));out=float(np.linalg.norm(vout))
            radii=[p.get('display_radius_px') or p.get('radius_px') for p in samples]
            small=small_ball_recovery and count==3 and all(r is not None for r in radii) and float(np.median(radii))<=3.5
            # Distant pickleballs may travel only one source pixel per
            # frame. Keep continuous measurable rebounds as candidates for
            # the strict publication gate rather than silently dropping them.
            if (min(speed,out)<(.55 if small else 1) or speed<(.75 if small else 3)
                    or (vin[1]<(.45 if small else 1.5) and not perspective_recovery)):continue
            if (perspective_recovery and not (vin[1]>0 and vout[1]<0)
                    and vin[1]-vout[1]<max(.9 if small else 2.,speed*.25)):continue
            angle=np.degrees(np.arccos(np.clip(np.dot(vin,vout)/max(speed*out,1e-9),-1,1)))
            if abs(vout[0]-vin[0])>max(2.,speed*.65):continue
            reverse=vout[1]<(-.35 if small else -.45)
            forward=vout[1]<vin[1]*.7 and vin[1]-vout[1]>max(2.,speed*.25) and angle<60
            if not (reverse or forward):continue
            if count==2 and (vin[1]-vout[1]<speed*.45 or abs(vout[0]-vin[0])>max(2.,speed*.35)):continue
            delta=vin-vout;dt=-float(np.dot(a[1]-b[1],delta))/max(float(np.dot(delta,delta)),1e-9)
            if not -1e-6<=dt<=ts[count]+1e-6:continue
            dt=float(np.clip(dt,0,ts[count]))
            pin,pout=a[1]+vin*dt,b[1]+vout*dt
            if np.linalg.norm(pin-pout)>max(4.,speed*.22):continue
            split=np.vstack([ts[:count,None]*vin+a[1],ts[count:,None]*vout+b[1]])
            if np.max(np.linalg.norm(xy-split,axis=1))>max(3.,speed*.3):continue
            smooth=np.column_stack([np.polyval(np.polyfit(ts,xy[:,k],2),ts) for k in (0,1)])
            smooth_error=float(np.mean((xy-smooth)**2));split_error=float(np.mean((xy-split)**2))
            if smooth_error<split_error*1.15+(.06 if small else .2):continue
            point=(pin+pout)/2
            frame=float(np.interp(dt,ts,[p['f'] for p in samples]));time=samples[count-1].get('t',samples[count-1]['f']/fps)+dt/fps
            hit_window=max(1,round(fps*.033))/fps if perspective_recovery else .12
            if any(abs(e['t']-time)<=hit_window and np.linalg.norm(point-np.asarray(e.get('image_xy',point)))<max(20,speed*.5) for e in hits):continue
            nearby=keys[max(0,bisect.bisect_left(keys,frame)-1):bisect.bisect_right(keys,frame+1)]
            if any(ball_hidden_by_person(point,p['bbox'],p.get('kpts'))
                   for key in nearby if abs(key-frame)<=2 for p in players[key]):continue
            result.append(dict(type='bounce',source='fitted_side_floor',frame=round(frame),frame_exact=frame,t=float(time),
                               image_xy=point.tolist(),ground_frame=frame,ground_time=float(time),ground_contact='estimated',
                               ground_evidence='measured_flight_break',needs_review=True,confidence='low',
                               floor_strength=smooth_error/(split_error+.2),
                               measured_fit=dict(center_image_xy=point.tolist(),contact_frame=frame,
                                   support_frames=[int(p['f']) for p in samples],
                                   bracket_frames=[int(samples[count-1]['f']),int(samples[count]['f'])],
                                   fit_residual_px=float(np.sqrt(np.mean(np.sum((xy-split)**2,axis=1)))),
                                   leg_mismatch_px=float(np.linalg.norm(pin-pout)))))
    if perspective_recovery:
        from .short_gap_contact import short_gap_landings
        result+=short_gap_landings(ball,fps,image_scale)
    return consolidate_floor_contacts(result+curved_side_landings(ball,events,players,fps,motion_samples,perspective_recovery),ball,fps)


def estimate_floor_contacts(events, ball, fps, view, players=None):
    measured=[p for p in ball if p.get('state')=='det']
    frames=[p['f'] for p in measured]
    people={int(k):v for k,v in (players or {}).items()};pkeys=sorted(people)
    hits=[e for e in events if e['type']=='hit' and e.get('source')!='trajectory_inference']
    result=[]
    for event in events:
        e=dict(event);result.append(e)
        if e['type']!='bounce' or e.get('ground_contact') in ('confirmed','rejected','estimated'):continue
        f=e['frame_exact'];point=np.asarray(e['image_xy'],float)
        if view=='side' and pkeys:
            pi=bisect.bisect_left(pkeys,f)
            nearby=[k for k in pkeys[max(0,pi-1):pi+1] if abs(k-f)<=2]
            if any(ball_hidden_by_person(point,p['bbox'],p.get('kpts'))
                   for k in nearby for p in people[k]):
                e.update(ground_contact='rejected',ground_evidence='airborne_near_player');continue
        # A racket turn is not a floor bounce. Shadow-confirmed half volleys
        # have already passed the separate visual verifier above.
        if any(abs(h['frame_exact']-f)<=max(3,fps*.12) and
               np.linalg.norm(point-np.asarray(h.get('image_xy',point)))<max(20,np.linalg.norm(point)*.025) for h in hits):
            e.update(ground_contact='rejected',ground_evidence='racket_turn');continue
        span=max(3 if fps<15 else 4,round(fps*.16));i=bisect.bisect_left(frames,f-span);j=bisect.bisect_right(frames,f+span)
        points=measured[i:j]
        before=[p for p in points if p['f']<f];after=[p for p in points if p['f']>f]
        minimum=2 if fps<15 else 3
        if len(before)<minimum or len(after)<minimum or len(points)<5:continue
        if len({p.get('seg',0) for p in points})!=1 or max(np.diff([p['f'] for p in points]))>max(2,fps*.1):continue
        t=np.array([p['f']-f for p in points],float)
        if all(p.get('t') is not None for p in points) and all(b['t']>a['t'] for a,b in zip(points,points[1:])):
            anchor=float(np.interp(f,[p['f'] for p in points],[p['t'] for p in points]))
            t=np.array([(p['t']-anchor)*fps for p in points])
        xy=np.array([[p['x'],p['y']] for p in points])
        left=t<0;right=t>0
        a=np.polyfit(t[left],xy[left],1);b=np.polyfit(t[right],xy[right],1)
        vin,vout=a[0],b[0];speed=np.linalg.norm(vin);out=np.linalg.norm(vout)
        if min(speed,out)<.6:continue
        angle=np.degrees(np.arccos(np.clip(np.dot(vin,vout)/(speed*out),-1,1)))
        if view in ('top','topdown'):
            plausible=.35<out/speed<.93 and angle<30
        else:
            forward_impact=(e.get('source')=='side_ground_impulse' and .2<out/speed<1.4 and angle<60 and
                            vout[1]<vin[1]*.8 and vin[1]-vout[1]>max(2,speed*.2) and
                            abs(vout[0]-vin[0])<max(2,speed*.5))
            # No person in reach (detected upstream): a strong image-y collapse is a floor turn
            # whatever the lateral change is (angled bounce, spin, perspective).
            isolated_impact=(e.get('source')=='side_isolated_floor' and vout[1]<vin[1]*.65 and
                             vin[1]-vout[1]>max(2,speed*.25))
            plausible=vin[1]>.7 and (isolated_impact or ((vout[1]<-.3 or forward_impact) and
                                                         abs(vout[0]-vin[0])<max(2,speed*.75)))
        if not plausible:continue
        # A smooth airborne apex/gradual perspective slowdown fits a parabola;
        # an impact produces a sharper break between two observed legs.
        smooth=np.polyval(np.polyfit(t,xy[:,0],2),t),np.polyval(np.polyfit(t,xy[:,1],2),t)
        smooth_error=float(np.mean((xy-np.column_stack(smooth))**2))
        fit=np.where((t<=0)[:,None],t[:,None]*a[0]+a[1],t[:,None]*b[0]+b[1])
        split_error=float(np.mean((xy-fit)**2))
        discontinuity=float(np.linalg.norm(a[1]-b[1]))
        if smooth_error<split_error*1.35+.08 or discontinuity>max(6,speed*1.5):continue
        observed=min(points,key=lambda p:abs(p['f']-f))
        e.update(ground_contact='estimated',ground_evidence='observed_trajectory_impulse',
                 ground_frame=observed['f'],ground_time=observed.get('t',observed['f']/fps),
                 image_xy=[observed['x'],observed['y']],needs_review=True,
                 floor_confidence='estimated',floor_strength=round(smooth_error/(split_error+.08),3))
    return result


def infer_shot_context(events, players, projections, fps, ball=()):
    """Infer diagonal service from a baseline start and observed flight history.

    Mid-rally footage stays rally context. No filename, score, player ID, or
    per-video timestamp is used to decide a serve.
    """
    snaps={int(k):v for k,v in projections.items()};keys=sorted(snaps)
    people={int(k):v for k,v in players.items()};pkeys=sorted(people)
    measured=[p for p in ball if p.get('state')=='det'];bframes=[p['f'] for p in measured]
    previous=None;shot=None;landed=False;result=[];scene_id=None
    for original in sorted(events,key=lambda e:e['frame_exact']):
        e=dict(original);result.append(e);f=e['frame_exact']
        if e.get('scene_id')!=scene_id:
            previous=None;shot=None;landed=False;scene_id=e.get('scene_id')
        if e['type']=='hit':
            xy=e.get('player_court_xy');index=bisect.bisect_left(pkeys,f)
            options=pkeys[max(0,index-1):index+1];pk=min(options,key=lambda k:abs(k-f)) if options else None
            person=next((p for p in people[pk] if p['id']==e.get('player_id')),None) if pk is not None and abs(pk-f)<=3 else None
            if xy is None and person:
                xy=person.get('court_xy')
                si=bisect.bisect_right(keys,f)-1;snap=snaps[keys[si]] if si>=0 and f-keys[si]<=fps else None
                if snap and snap.get('orientation')=='side_on':
                    a,b,c,d=person['bbox'];xy=CourtHomography(snap['H']).image_to_court([[(a+c)/2,d]])[0]
                if xy is None and person.get('scene_xy') is not None:xy=np.asarray(person['scene_xy'])*[COURT_W,COURT_L]
                if xy is None:
                    si=bisect.bisect_right(keys,f)-1;snapshot=snaps[keys[si]] if si>=0 and f-keys[si]<=fps else None
                    if snapshot:
                        a,b,c,d=person['bbox'];top=snapshot.get('view') in ('top','topdown')
                        anchor=[(a+c)/2,(b+d)/2 if top else d]
                        xy=CourtHomography(snapshot['H']).image_to_court([anchor])[0]
            if xy is not None:e['player_court_xy']=list(map(float,xy))
            if previous is not None:
                start=previous['frame_exact'];flight=measured[bisect.bisect_left(bframes,start):bisect.bisect_right(bframes,f)]
                e['flight_complete']=bool(len(flight)>=max(3,(f-start)*.85) and flight[0]['f']-start<=2 and f-flight[-1]['f']<=2 and
                    max(np.diff([p['f'] for p in flight]),default=0)<=2 and len({p.get('seg',0) for p in flight})==1)
            idle=previous is None or e['t']-previous['t']>4
            baseline=xy is not None and min(abs(xy[1]),abs(xy[1]-COURT_L))<1.3
            lo=bisect.bisect_left(bframes,f-fps*.45);hi=bisect.bisect_left(bframes,f)
            incoming=measured[lo:hi]
            outgoing=measured[hi:bisect.bisect_right(bframes,f+fps*.2)]
            def speed(points):
                if len(points)<3:return None
                return float(np.linalg.norm(np.array([points[-1]['x']-points[0]['x'],points[-1]['y']-points[0]['y']]))/max(1,points[-1]['f']-points[0]['f']))
            si,so=speed(incoming),speed(outgoing)
            release=so is not None and (si is None or si<max(.7,so*.3))
            serve=e.get('shot_kind')=='serve' or (idle and baseline and release)
            if serve and xy is not None:
                e.update(shot_kind='serve',serve_inferred=not e.get('serve_confirmed',False),
                         target_half='far' if xy[1]<NET_Y else 'near',
                         target_column='right' if xy[0]<COURT_W/2 else 'left')
            else:e.setdefault('shot_kind','rally')
            shot=e;landed=False;previous=e
        elif e['type']=='bounce' and e.get('ground_contact') in ('confirmed','estimated'):
            if e.get('ground_evidence')!='user_confirmed':
                e['shot_kind']=shot.get('shot_kind','rally') if shot and not landed else 'rally'
                if shot and not landed and shot.get('shot_kind')=='serve':
                    for name in ('target_half','target_column','serve_inferred'):e[name]=shot.get(name)
                e['context_inferred']=True
            e['first_landing']=not landed
            if shot:e['hitter_court_xy']=shot.get('player_court_xy')
            # On overhead footage a measured trip to the other half and back
            # proves that contact/bounce history is incomplete when the latest
            # recognised hitter and this landing are on the same half. Keep
            # the spatial call, without inventing a missed hit or a rule fault.
            si=bisect.bisect_right(keys,f)-1;snap=snaps[keys[si]] if si>=0 else None
            hitter=e.get('hitter_court_xy')
            if shot and hitter is not None and snap and snap.get('view') in ('top','topdown') and e.get('image_xy') is not None:
                h=CourtHomography(snap['H']);landing=h.image_to_court([e['image_xy']])[0]
                flight=measured[bisect.bisect_right(bframes,shot['frame_exact']):bisect.bisect_left(bframes,f)]
                if len(flight)>=2 and (hitter[1]<NET_Y)==(landing[1]<NET_Y):
                    ys=h.image_to_court([[p['x'],p['y']] for p in flight])[:,1]
                    opposite=ys>NET_Y+.25 if hitter[1]<NET_Y else ys<NET_Y-.25
                    if np.count_nonzero(opposite)>=2:
                        e.update(contact_history_incomplete=True,needs_review=True,shot_kind='rally')
                        e.pop('hitter_court_xy',None)

            landed=True
    return result


def apply_play_faults(events,stroke_faults=True,keep_dead_landings=False):
    """Keep spatial landing and loss-of-rally faults separate on each event."""
    result=[];last_hit=None;first=None;stage=None;server_half=None;last_t=None;dead=False;uncertain_floor=False;dead_time=None;scene_id=None
    for original in sorted(events,key=lambda e:e['frame_exact']):
        e=dict(original);result.append(e)
        if e.get('scene_id')!=scene_id:
            last_hit=None;first=None;stage=None;dead=False;uncertain_floor=False;last_t=None;dead_time=None;scene_id=e.get('scene_id')
        e.pop('after_rally_end',None)
        if e.pop('fault',False) and e['type']=='hit':
            for name in ('verdict','rule_reason','rule'):e.pop(name,None)
        if e['type'] not in ('hit','bounce'):continue
        if last_t is not None and e['t']-last_t>4:
            last_hit=None;first=None;stage=None;dead=False;uncertain_floor=False
        last_t=e['t']
        if e['type']=='hit':
            if dead and dead_time is not None and e['t']-dead_time>=1:
                dead=False;first=None;stage=None
            if e.get('shot_kind')=='serve':
                stage='receive_bounce';server_xy=e.get('player_court_xy')
                server_half=server_xy[1]<NET_Y if server_xy is not None else None;dead=False
            elif stroke_faults and not dead and stage in ('receive_bounce','server_bounce') and e.get('player_court_xy') is not None:
                near=e['player_court_xy'][1]<NET_Y
                if server_half is not None and near==(server_half if stage=='server_bounce' else not server_half) and e.get('flight_complete') and not uncertain_floor:
                    e.update(fault=True,verdict='OUT',rule_reason='volley_before_required_bounce',
                             rule='10.A',needs_review=True);dead=True;dead_time=e['t']
            elif stage=='receive_hit':stage='server_bounce'
            elif stage=='server_hit':stage='open'
            last_hit=e;first=None;uncertain_floor=False
        elif e.get('ground_contact') not in ('confirmed','estimated','rejected'):
            uncertain_floor=True
        elif e.get('ground_contact') in ('confirmed','estimated') and e.get('verdict'):
            if e.get('contact_history_incomplete'):
                last_hit=None;first=None;stage=None;dead=False;dead_time=None;uncertain_floor=True
            e.setdefault('spatial_verdict',e['verdict'])
            if dead:
                e['after_rally_end']=True
                if keep_dead_landings:
                    e['verdict']=e['spatial_verdict'];e['rule_reason']='inside_court' if e['verdict']=='IN' else 'outside_court'
                else:e.pop('verdict',None)
                e.pop('fault',None);continue
            if first is not None and last_hit is not None:
                e.update(verdict='OUT',rule_reason='double_bounce',rule='10.B.1',fault=True);dead=True;dead_time=e['t']
            elif e['verdict']=='OUT':dead=True;dead_time=e['t']
            else:
                first=e
                if stage=='receive_bounce':stage='receive_hit'
                elif stage=='server_bounce':stage='server_hit'
    return result


def same_floor_contact(a,b,fps):
    """Match overlapping observations of an impact, not all bounces in a second."""
    if a.get('type')!='bounce' or b.get('type')!='bounce' or a.get('scene_id')!=b.get('scene_id'):return False
    dt=abs(a.get('ground_frame',a['frame_exact'])-b.get('ground_frame',b['frame_exact']))
    if dt>max(2,fps*.18):return False
    if a.get('ground_contact')==b.get('ground_contact')=='confirmed' and dt>max(1,fps*.06):return False
    if a.get('preceding_hit') is not None and b.get('preceding_hit') is not None and abs(a['preceding_hit']-b['preceding_hit'])>fps*.18:return False
    if a.get('image_xy') is None or b.get('image_xy') is None:return False
    radius=max(8.,min(180.,max(a.get('impact_motion_px',0),b.get('impact_motion_px',0))))
    return np.linalg.norm(np.asarray(a['image_xy'])-b['image_xy'])<=radius


def consolidate_floor_contacts(events,ball,fps):
    """One floor event per observed impact, before applying the two-bounce rule."""
    result=[];landings=[];last_hit=None
    measured=[p for p in ball if p.get('state')=='det'];frames=[p['f'] for p in measured]
    for original in sorted(events,key=lambda e:e['frame_exact']):
        e=dict(original)
        if e['type']=='hit':last_hit=e['frame_exact']
        if e['type']!='bounce' or e.get('ground_contact') not in ('confirmed','estimated'):
            result.append(e);continue
        e['preceding_hit']=last_hit
        span=max(3,fps*.12);nearby=measured[bisect.bisect_left(frames,e['frame_exact']-span):bisect.bisect_right(frames,e['frame_exact']+span)]
        if len(nearby)>1:
            e['impact_motion_px']=min(180.,float(np.linalg.norm(np.ptp([[p['x'],p['y']] for p in nearby],axis=0)))*.5)
        duplicate=next((old for old in reversed(landings[-3:]) if same_floor_contact(old,e,fps) and
                        not (last_hit is not None and old['frame_exact']<last_hit<e['frame_exact'])),None)
        if duplicate is None:
            result.append(e);landings.append(e);continue
        def rank(candidate):
            fit=candidate.get('measured_fit') or candidate
            support=fit.get('support_frames') or []
            try:
                good_fit=len(set(support))>=6 and float(fit.get('fit_residual_px',float('inf')))<=4. and float(fit.get('leg_mismatch_px',float('inf')))<=4.
            except (TypeError,ValueError):good_fit=False
            return (candidate.get('ground_contact')=='confirmed',good_fit,candidate.get('floor_strength',0))
        old_rank=rank(duplicate)
        new_rank=rank(e)
        if new_rank>old_rank:
            result[result.index(duplicate)]=e;landings[landings.index(duplicate)]=e
    max_dt=max(3.,fps*.12)
    cleaned=[]
    for e in result:
        if e.get('type')=='hit' and e.get('source')=='trajectory_inference' and e.get('image_xy') is not None:
            ex,ey=e['image_xy']
            if any(abs(b.get('ground_frame',b['frame_exact'])-e['frame_exact'])<=max_dt and
                   b.get('image_xy') is not None and
                   np.hypot(b['image_xy'][0]-ex,b['image_xy'][1]-ey)<=35.
                   for b in landings):
                continue
        cleaned.append(e)
    return sorted(cleaned,key=lambda e:e['frame_exact'])
