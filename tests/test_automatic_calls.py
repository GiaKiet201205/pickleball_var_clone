"""Automatic workflow: no manually supplied phase, landing or service box."""
import json
import unittest
from pathlib import Path
from pickvar.automatic_calls import estimate_floor_contacts,infer_shot_context,apply_play_faults
from pickvar.near_court import apply_near_half_calls
from pickvar.rally_rules import rally_outcomes,automatic_match
from pickvar.events import compute_events
from pickvar.config import load_config
from tests import test_near_court as court_helpers
from tests.test_rules_and_ground import hit,bounce


def path(view='side',smooth=False):
    return [dict(f=f,x=300+(5 if f<=10 else 3)*(f-10),
                 y=(300-.3*(f-10)**2 if smooth else 300-5*abs(f-10)) if view=='side' else 200.,
                 t=f/30,state='det',seg=1) for f in range(21)]


def candidate():
    return dict(type='bounce',frame=10,frame_exact=10.,t=10/30,image_xy=[300,300],ground_contact='unconfirmed')


class AutomaticCallsTests(unittest.TestCase):
    def test_sharp_measured_impulse_gets_estimated_floor_without_confirmation(self):
        for view in ('side','top'):
            e=estimate_floor_contacts([candidate()],path(view),30,view)[0]
            self.assertEqual(e['ground_contact'],'estimated',view)
            self.assertTrue(e['needs_review']);self.assertEqual(e['ground_frame'],10)

    def test_perspective_floor_can_keep_positive_image_y_velocity(self):
        points=[dict(f=f,x=300+4*(f-10),y=300+(12 if f<=10 else 3)*(f-10),t=f/30,state='det',seg=1) for f in range(21)]
        event=dict(candidate(),source='side_ground_impulse')
        result=estimate_floor_contacts([event],points,30,'side')[0]
        self.assertEqual(result['ground_contact'],'estimated')
        events=compute_events(points,{},None,30,'side',load_config())
        self.assertTrue(any(e.get('source')=='side_ground_impulse' for e in events))

    def test_unobserved_return_does_not_become_a_false_same_side_fault(self):
        import numpy as np
        points=[dict(f=f,x=300,y=y,t=f/30,state='det',seg=1) for f,y in [(0,1000),(2,700),(4,300),(6,350),(8,700),(10,900)]]
        events=[hit(0,'P3',(3,10)),dict(bounce(10,(3,9)),image_xy=[300,900])]
        snap=dict(H=np.diag([.01,.01,1]).tolist(),view='topdown',scope='full',source='automatic_white_lines',uncertainty_m=.02)
        inferred=infer_shot_context(events,{}, {0:snap},30,points)
        self.assertTrue(inferred[-1]['contact_history_incomplete'])
        self.assertNotIn('hitter_court_xy',inferred[-1])
        called=apply_near_half_calls(inferred,{}, {0:snap},30,load_config(),automatic=True)
        self.assertEqual(called[-1]['verdict'],'IN')
        self.assertIsNone(rally_outcomes(called,automatic=True)[0]['winner'])
        self.assertEqual(sum(e['type']=='hit' for e in called),1)

    def test_shadow_contact_is_detected_without_an_image_trajectory_turn(self):
        import numpy as np
        from pickvar.ground_contact import shadow_landings
        points=[dict(f=f,x=100+f*5,y=200+f*4,t=f/30,state='det',seg=1) for f in range(5)]
        def sample(distance):return dict(radius=2,distance=distance,vector=np.array([distance,0.]))
        samples={1:sample(10),2:sample(2),3:sample(10)}
        contacts=shadow_landings(points,samples,30)
        self.assertEqual(len(contacts),1);self.assertEqual(contacts[0]['ground_frame'],2)
        self.assertEqual(shadow_landings(points,{1:sample(10),2:sample(10),3:sample(10)},30),[])

    def test_smooth_airborne_apex_is_not_a_floor_impact(self):
        points=path(smooth=True)
        for p in points:p['x']=300+5*(p['f']-10)
        e=estimate_floor_contacts([candidate()],points,30,'side')[0]
        self.assertEqual(e['ground_contact'],'unconfirmed')

    def test_hit_turn_and_visual_airborne_rejection_cannot_become_floor(self):
        strike=dict(candidate(),type='hit')
        e=estimate_floor_contacts([strike,candidate()],path(),30,'side')[1]
        self.assertEqual(e['ground_contact'],'rejected')
        e=dict(candidate(),ground_contact='rejected')
        self.assertEqual(estimate_floor_contacts([e],path(),30,'side')[0]['ground_contact'],'rejected')

    def test_real_side_strike_and_floor_remain_distinct_and_touch_count_unchanged(self):
        p=json.loads((Path(__file__).parent/'fixtures/side_strike_and_ground_bounce.json').read_text())
        people={int(k):v for k,v in p['players'].items()}
        events=compute_events(p['ball'],people,None,p['fps'],p['view'],load_config())
        output=estimate_floor_contacts(events,p['ball'],p['fps'],p['view'],people)
        self.assertFalse(any(e['type']=='hit' for e in output))
        floors=[e for e in output if e.get('ground_contact')=='estimated']
        self.assertEqual(len(floors),1);self.assertLess(abs(floors[0]['frame']-79),2)

    def test_sparse_or_interpolated_track_does_not_invent_floor(self):
        for points in (path()[::5],[dict(p,state='interp') for p in path()]):
            self.assertEqual(estimate_floor_contacts([candidate()],points,30,'side')[0]['ground_contact'],'unconfirmed')

    def test_serve_context_target_is_inferred_from_baseline_release(self):
        points=[dict(f=f,x=20+max(0,f-30)*10,y=50,state='det') for f in range(18,38)]
        events=[dict(hit(30,xy=(1,-.3)),team='A'),bounce(40,(4,8),ground_evidence='shadow_convergence')]
        events=infer_shot_context(events,{}, {},30,points)
        self.assertEqual(events[0]['shot_kind'],'serve')
        self.assertEqual(events[1]['target_half'],'far');self.assertEqual(events[1]['target_column'],'right')

    def test_mid_rally_incoming_flight_is_not_assumed_to_be_a_serve(self):
        points=[dict(f=f,x=f*10,y=50,state='det') for f in range(18,38)]
        e=infer_shot_context([hit(30,xy=(1,-.3))],{}, {},30,points)[0]
        self.assertEqual(e['shot_kind'],'rally')

    def test_automatic_calls_have_nominal_in_out_instead_of_manual_review_gate(self):
        helper=court_helpers.NearCourtTests();cfg=load_config()
        snap={'H':helper.homography().H.tolist(),'source':'automatic_white_lines','scope':'full','uncertainty_m':.08}
        for xy,kind,target,want,reason in [((2,4.572),'rally',None,'IN','inside_court'),
                ((4,8.839),'serve','right','OUT','serve_kitchen'),
                ((1,11),'serve','right','OUT','wrong_service_court'),
                ((0,2),'rally',None,'IN','inside_court'),
                ((-.3,2),'rally',None,'OUT','outside_court')]:
            e=helper.bounce(*xy);e.update(ground_contact='estimated',shot_kind=kind,target_half='far',target_column=target)
            call=apply_near_half_calls([e],{}, {0:snap},30,cfg,automatic=True)[0]
            self.assertEqual(call['verdict'],want);self.assertEqual(call['rule_reason'],reason)
            if reason=='serve_kitchen':self.assertEqual(call['spatial_verdict'],'IN')

    def test_two_bounce_fault_is_out_without_claiming_spatial_out(self):
        e=apply_play_faults([hit(),bounce(15),bounce(30)])
        self.assertEqual(e[-1]['verdict'],'OUT');self.assertEqual(e[-1]['spatial_verdict'],'IN')
        self.assertEqual(rally_outcomes(e,automatic=True)[0]['winner'],'A')

    def test_volley_before_serve_bounce_is_automatic_out_fault(self):
        serve=hit(0,shot_kind='serve',serve_inferred=True)
        e=apply_play_faults([serve,dict(hit(10,'P3',(2,10)),flight_complete=True)])
        self.assertTrue(e[-1]['fault']);self.assertEqual(e[-1]['verdict'],'OUT')
        r=rally_outcomes(e,automatic=True)[0]
        self.assertEqual(r['winner'],'A');self.assertFalse(r['requires_confirmation'])

    def test_missing_bounce_observations_do_not_fabricate_a_volley_fault(self):
        serve=hit(0,shot_kind='serve',serve_inferred=True)
        e=apply_play_faults([serve,hit(10,'P3',(2,10))])
        self.assertNotIn('fault',e[-1])
        self.assertIsNone(rally_outcomes(e,automatic=True)[0]['winner'])

    def test_estimated_floor_can_end_rally_but_single_in_does_not_award_point(self):
        serve=dict(hit(0,shot_kind='serve',serve_inferred=True),team='A')
        one=dict(bounce(15),ground_contact='estimated',needs_review=True)
        rallies=rally_outcomes([serve,one],automatic=True)
        self.assertEqual(automatic_match([serve,one],rallies)['scores'],{'A':0,'B':0})
        events=[serve,one,dict(bounce(30),ground_contact='estimated')]
        rallies=rally_outcomes(events,automatic=True)
        self.assertEqual(automatic_match(events,rallies)['scores'],{'A':1,'B':0})
        self.assertEqual(automatic_match([],rallies)['scores'],{'A':0,'B':0})

    def test_near_scope_includes_kitchen_and_baseline_and_does_not_treat_net_touch_as_fault(self):
        helper=court_helpers.NearCourtTests();cfg=load_config()
        snap={'H':helper.homography().H.tolist(),'source':'automatic_white_lines','scope':'near','view':'side','uncertainty_m':.02}
        # Net-touched shots are out on the side camera, even if the ball
        # would otherwise land inside the near half.
        for xy in ((2,4.8),(2,4.572),(2,.0)):
            e=helper.bounce(*xy)
            e.update(shot_kind='rally',net_contact=True,first_landing=True,hitter_court_xy=[2,10])
            call=apply_near_half_calls([e],{}, {0:snap},30,cfg,automatic=True)[0]
            self.assertEqual(call['verdict'],'OUT');self.assertEqual(call['court_scope'],'near')
        far=helper.bounce(2,10);far.update(shot_kind='rally')
        self.assertNotIn('verdict',apply_near_half_calls([far],{}, {0:snap},30,cfg,automatic=True)[0])

    def test_failed_return_landing_back_on_hitter_side_is_out_and_not_an_extra_hit(self):
        helper=court_helpers.NearCourtTests();cfg=load_config()
        snap={'H':helper.homography().H.tolist(),'source':'automatic_white_lines','scope':'near','view':'side','uncertainty_m':.02}
        # A shot into the net falls back on the near-side hitter's court.
        strike=dict(hit(0,xy=(2,2)),image_xy=[300,300])
        floor=helper.bounce(2,6)
        floor.update(shot_kind='rally',net_contact=True,first_landing=True,hitter_court_xy=[2,2])
        events=apply_near_half_calls([strike,floor],{}, {0:snap},30,cfg,automatic=True)
        self.assertNotIn('verdict',events[0]);self.assertEqual(events[1]['verdict'],'OUT')
        self.assertEqual(events[1]['rule_reason'],'ball_contacted_net')
        self.assertEqual(sum(e['type']=='hit' for e in events),1)
        self.assertEqual(rally_outcomes(events,automatic=True)[0]['winner'],'B')

    def test_missing_court_cannot_fabricate_a_boundary(self):
        self.assertNotIn('verdict',apply_near_half_calls([candidate()],{}, {},30,load_config(),automatic=True)[0])


class ContinuousFloorDisplayTests(unittest.TestCase):
    def test_every_measured_landing_keeps_spatial_call_after_rally_end(self):
        events=[dict(type='bounce',frame_exact=f,frame=f,t=f/30,ground_contact='confirmed',verdict=v) for f,v in [(1,'OUT'),(10,'IN'),(20,'OUT')]]
        output=apply_play_faults(events,stroke_faults=False,keep_dead_landings=True)
        self.assertEqual([e['verdict'] for e in output],['OUT','IN','OUT'])
        self.assertTrue(output[1]['after_rally_end'])
        self.assertNotIn('fault',output[1])


class BetweenFrameFloorTests(unittest.TestCase):
    def test_perspective_bounce_between_irregular_samples_is_found_without_y_reversal(self):
        from pickvar.automatic_calls import fitted_side_landings
        samples=[(0.,40.,20.),(.08,48.,29.6),(.2,60.,44.),(.34,74.,54.8),(.44,84.,56.8),(.55,95.,59.)]
        ball=[dict(f=i,t=t,x=x,y=y,seg=1,state='det') for i,(t,x,y) in enumerate(samples)]
        result=fitted_side_landings(ball,[],{},10)
        self.assertEqual(len(result),1)
        self.assertAlmostEqual(result[0]['ground_time'],.28,places=2)
        self.assertEqual(result[0]['ground_contact'],'estimated')
        # The same bend at an observed paddle is a strike, not a floor event.
        hit=dict(type='hit',t=.28,image_xy=result[0]['image_xy'])
        self.assertEqual(fitted_side_landings(ball,[hit],{},10),[])
        # A smooth airborne arc cannot acquire a floor label.
        for p in ball:p['y']=40+120*p['t']-80*p['t']**2
        self.assertEqual(fitted_side_landings(ball,[],{},10),[])

    def test_missing_flight_or_camera_cut_does_not_confirm_a_landing(self):
        from pickvar.automatic_calls import fitted_side_landings
        ball=path();ball[10]['seg']=2
        result=fitted_side_landings(ball,[],{},30)
        self.assertFalse(any(abs(e['ground_time']-1/3)<.1 for e in result))


class CurvedFlightLandingTests(unittest.TestCase):
    def test_accelerating_incoming_flight_needs_only_two_post_impact_observations(self):
        from pickvar.automatic_calls import curved_side_landings
        times=[0,.07,.15,.22,.38,.45]
        ball=[dict(f=i,t=t,x=10+400*t,y=50+200*t+600*t*t-500*max(0,t-.3),state='det',seg=1) for i,t in enumerate(times)]
        found=curved_side_landings(ball,[],{},15)
        self.assertEqual(len(found),1)
        self.assertAlmostEqual(found[0]['t'],.3,places=3)
        self.assertEqual(found[0]['ground_contact'],'estimated')
        # A natural airborne parabola has no velocity impulse.
        for p in ball:p['y']=50+200*p['t']+600*p['t']**2
        self.assertEqual(curved_side_landings(ball,[],{},15),[])


class FastLandingDedupTests(unittest.TestCase):
    def test_two_fits_of_one_fast_bounce_do_not_create_a_double_bounce_fault(self):
        from pickvar.automatic_calls import consolidate_floor_contacts
        ball=[dict(f=f,x=150*f,y=300,state='det',seg=1) for f in range(5)]
        a=dict(type='bounce',frame=1,frame_exact=1.,t=1/30,image_xy=[150,300],ground_contact='estimated',verdict='IN',floor_strength=.4)
        b=dict(a,frame=2,frame_exact=2.,t=2/30,image_xy=[300,300],floor_strength=1.5)
        result=consolidate_floor_contacts([a,b],ball,30)
        self.assertEqual(len(result),1);self.assertEqual(result[0]['frame'],2)
        # Visually confirmed separate contacts retain their own identities.
        a['ground_contact']=b['ground_contact']='confirmed';b.update(frame=4,frame_exact=4.)
        self.assertEqual(len(consolidate_floor_contacts([a,b],ball,30)),2)


class BallStreakEvidenceTests(unittest.TestCase):
    def test_forward_curved_fit_waits_until_streak_direction_changes(self):
        from pickvar.automatic_calls import curved_side_landings
        times=[0,.07,.15,.22,.38,.45]
        ball=[dict(f=i,t=t,x=10+400*t,y=50+200*t+600*t*t-500*max(0,t-.3),state='det',seg=1) for i,t in enumerate(times)]
        axes={3:dict(axis=[0.,1.],aspect=2.),4:dict(axis=[0.,1.],aspect=2.)}
        self.assertEqual(curved_side_landings(ball,[],{},15,axes),[])
        axes[4]['axis']=[1.,0.]
        self.assertEqual(len(curved_side_landings(ball,[],{},15,axes)),1)
