"""Regression coverage for the strict sequential publication gate."""
from pickvar.buffered_floor_evidence import ground_publication_evidence,check_buffered_call
from pickvar.buffered_landings import reconcile_buffered_landings
from pickvar.tracker import BallTracker


def samples(*, rebound=True, gap=False):
    return [dict(f=f,t=f/60,x=100.+2*(f-30),y=300.+(2 if f<=30 or not rebound else -1.4)*(f-30),
                 state='interp' if gap and f==30 else 'det',seg=1,conf=.8,radius_px=3.)
            for f in range(25,36)]


def call(verdict='IN', **kw):
    e=dict(type='bounce',frame=30,frame_exact=30.,ground_frame=30.,t=.5,scene_id=0,
           image_xy=[100,300],court_xy=[-0.4,4.] if verdict=='OUT' else [3.,4.],
           verdict=verdict,ground_contact='estimated',ground_evidence='measured_flight_break',
           verified_boundary=True,event_status='settled')
    return dict(e,**kw)


def test_real_measured_rebound_and_airborne_turn():
    assert ground_publication_evidence(call(),samples(),{},60)==('continuous_measured_rebound',None)
    assert ground_publication_evidence(call(),samples(rebound=False),{},60)[1]=='no_observed_floor_rebound'
    assert ground_publication_evidence(call(occluded=True),samples(),{},60)[1]=='ground_unconfirmed'


def test_perspective_rebound_can_keep_same_image_y_direction():
    for incoming,outgoing in [(12.,3.),(-2.,-6.)]:
        ball=[dict(f=f,t=f/60,x=100+3*(f-30),y=300+(incoming if f<=30 else outgoing)*(f-30),
                   state='det',seg=1,conf=.8,radius_px=3.) for f in range(25,36)]
        event=call(source='fitted_side_floor',measured_fit={'support_frames':list(range(25,36))})
        assert ground_publication_evidence(event,ball,{},60)==('continuous_measured_rebound',None)
        assert ground_publication_evidence(dict(event,verdict='OUT',court_xy=[-.4,4]),ball,{},60)[1]=='perspective_out_requires_shadow'
        assert check_buffered_call(event,ball,{},60,1.,{},lambda *args:'low_racket_proximity',[],[])[1]=='low_racket_proximity'


def test_distant_real_rebound_velocity_jitter_has_bounded_slack():
    # Measured 60 FPS approach/departure from frame 3754 of train_1588_1.
    xy=[(998.71,436.48),(999.47,439.68),(999.85,442.88),(1000.23,446.08),
        (1000.98,441.94),(1000.98,437.80),(1001.73,432.52)]
    ball=[dict(f=3751+i,t=(3751+i)/60,x=x,y=y,state='det',seg=1,radius_px=2.) for i,(x,y) in enumerate(xy)]
    event=call(frame=3754,frame_exact=3753.991377100916,ground_frame=3753.991377100916,
               image_xy=[1000.6932943446475,445.89886966326424])
    assert ground_publication_evidence(event,ball,{},60,1.5)==('continuous_measured_rebound',None)
    # A large clean powered stroke must not get the jitter allowance.
    powered=samples()
    for p in powered:
        if p['f']>30:p['y']=300-10*(p['f']-30)
    assert ground_publication_evidence(call(),powered,{},60)[1]=='powered_rebound'


def test_normal_shallow_rebound_does_not_get_new_lateral_speed_threshold():
    ball=samples()
    for p in ball:p['x']=100+20*(p['f']-30)
    assert ground_publication_evidence(call(),ball,{},60)==('continuous_measured_rebound',None)


def test_away_rebound_is_proposed_only_when_perspective_recovery_enabled():
    from pickvar.automatic_calls import fitted_side_landings
    ball=[dict(f=f,t=f/60,x=100+3*(f-30),y=300+(-2 if f<=30 else -6)*(f-30),
               state='det',seg=1,conf=.8,radius_px=3.) for f in range(25,36)]
    assert not fitted_side_landings(ball,[],{},60)
    proposed=fitted_side_landings(ball,[],{},60,perspective_recovery=True)
    assert any(abs(e['frame_exact']-30)<1 for e in proposed)


def test_out_far_wall_and_racket_risk_require_independent_shadow():
    assert ground_publication_evidence(call('OUT'),samples(),{},60)[0]=='continuous_measured_rebound'
    assert ground_publication_evidence(call('OUT',court_xy=[3,15]),samples(),{},60)[1]=='far_out_requires_shadow'
    nearby={30:[{'bbox':[80,100,150,360]}]}
    assert ground_publication_evidence(call('OUT'),samples(),nearby,60)[1]=='out_near_player_requires_shadow'
    assert check_buffered_call(call(),samples(),{},60,1.,{},lambda *a:'low_racket_proximity',[],[])[1]=='low_racket_proximity'
    assert check_buffered_call(call(),samples(),{},60,1.,{},None,[],[])[1]=='ground_pose_unavailable'


def test_interpolation_and_track_switch_cannot_prove_impact():
    track=samples(gap=True)
    for p in track:
        if abs(p['f']-30)<=1:p['state']='interp'
    assert ground_publication_evidence(call(),track,{},60)[1]=='contact_not_measured'
    track=samples()
    for p in track:
        if p['f']>30:p['seg']=2
    assert ground_publication_evidence(call(),track,{},60)[1]=='missing_measured_contact_legs'


def test_eof_never_restores_unproved_red_or_matches_pose_veto():
    good=call('OUT',ground_publication_evidence='continuous_measured_rebound')
    early=call('OUT')
    final=dict(early,result_kind='single_camera_estimate',decision_code=2)
    assert reconcile_buffered_landings([early],[final],60,require_ground_proof=True)[0]==[]
    assert len(reconcile_buffered_landings([good],[],60,require_ground_proof=True)[0])==1
    bad=dict(good,proposal_status='deferred',review_reason='no_observed_floor_rebound')
    assert reconcile_buffered_landings([good],[],60,rejected=[bad],require_ground_proof=True)[0]==[]


def test_confirmed_acquisition_prefix_and_reseed_after_direction_change():
    t=BallTracker(acquire_confirm=2,acquire_min_conf=.1,far_acquire=True)
    t.set_frame_size(1280,720)
    t.set_court_hint([[100,650],[1180,650],[770,290],[510,290]])
    assert t.update(0,[(620,250,.7)]) is None
    assert t.update(1,[(623,250,.7)])['state']=='det'
    assert t.confirmed_prefix[0]['f']==0 and t.confirmed_prefix[0]['display_recovered']
    assert t.update(2,[(700,265,.8)])['state']=='pred'
    point=t.update(3,[(704,266,.8)])
    assert point['state']=='det' and point['seg']==2 and t.confirmed_prefix[0]['f']==2


def test_far_small_ball_rebound_proposal_is_not_dropped_by_near_speed_threshold():
    from pickvar.automatic_calls import fitted_side_landings
    ball=[dict(f=f,t=f/60,x=200+f*.6,y=250+(f-30)*(1.8 if f<=30 else -.8),
               seg=1,state='det',radius_px=2.,conf=.8) for f in range(25,36)]
    assert not fitted_side_landings(ball,[],{},60)
    candidates=fitted_side_landings(ball,[],{},60,small_ball_recovery=True)
    assert any(abs(e['frame_exact']-30)<1 for e in candidates)


def test_final_paint_can_refine_but_never_create_or_reverse_a_proved_call():
    from pickvar.buffered_landings import final_verified_candidates
    good=call(ground_publication_evidence='continuous_measured_rebound')
    paint=dict(call(),result_kind='single_camera_estimate',decision_code=1,image_xy=[100.,303.])
    calls,blocked=final_verified_candidates([good],[paint],60)
    assert calls[0]['image_xy']==[100.,303.] and not blocked
    assert final_verified_candidates([], [paint],60)==([],[])
    out=dict(paint,verdict='OUT',decision_code=2)
    calls,blocked=final_verified_candidates([good],[out],60)
    assert not calls and blocked[0]['review_reason']=='paint_boundary_disagrees'


def test_shadow_support_can_authorize_real_far_out():
    event=call('OUT',court_xy=[3,14],ground_contact='confirmed',ground_evidence='shadow_convergence')
    obs={28:dict(radius=2,distance=8,vector=[0,8]),30:dict(radius=2,distance=2,vector=[0,2]),
         32:dict(radius=2,distance=8,vector=[0,8])}
    # delta used at 60 fps is 1 or 4, not 2.
    obs[26]=obs[28];obs[34]=obs[32]
    assert ground_publication_evidence(event,samples(),{},60,visual_samples=obs)[0]=='measured_shadow_contact'


def test_strict_live_publication_cannot_emit_airborne_out():
    from backend.app.main import LiveEventSummary
    from pickvar.config import load_config
    from collections import Counter
    from unittest.mock import patch
    cfg=load_config()
    cfg['analyze'].update(buffered_verified_calls=True,buffered_strict_floor=True)
    summary=LiveEventSummary()
    e=call('OUT')
    with patch('backend.app.main.compute_events',return_value=[e]), \
            patch('backend.app.main.fitted_side_landings',return_value=[]):
        summary.update(samples(rebound=False),{},100,60,None,'side',cfg,{},Counter(),
                       analysis_spans=[dict(start=0,end=100,scene_id=0)],contact_guard=lambda *a:None)
    assert not summary.event_log and summary.bounces==0
    assert sum(summary.bounce_rejections.values())>=1
