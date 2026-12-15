import copy
import unittest
from unittest.mock import MagicMock,patch
import cv2
import numpy as np
from pickvar.court import COURT_L,COURT_W,NET_Y,NVZ_Y0,NVZ_Y1,CourtHomography,court_segments
from pickvar.rally_rules import landing_rule,rally_outcomes,score_confirmed_rallies,preserve_rally_confirmations
from pickvar.ground_contact import ball_shadow,shadow_contact_evidence,verify_ground_contacts
from pickvar.camera_view import resolve_camera,camera_from_frame
from tests import test_near_court as court_test_helpers


def overhead_paint():
    corners=np.float32([[145,90],[605,107],[570,1125],[105,1110]])
    h=CourtHomography(cv2.getPerspectiveTransform(corners,np.float32([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])))
    image=np.full((1280,720,3),(160,90,30),np.uint8)
    for a,b in court_segments():
        p,q=np.rint(h.court_to_image([a,b])).astype(int);cv2.line(image,tuple(p),tuple(q),(245,245,245),3)
    return image,h


def hit(frame=0,label='P1',xy=(2,2),**extra):
    return dict(type='hit',frame=frame,frame_exact=float(frame),t=frame/30,
                player_label=label,player_court_xy=list(xy),confidence='estimated',**extra)


def bounce(frame,xy=(2,10),verdict='IN',**extra):
    return dict(type='bounce',frame=frame,frame_exact=float(frame),t=frame/30,
                court_xy=list(xy),verdict=verdict,ground_contact='confirmed',**extra)


class RulesTests(unittest.TestCase):
    def test_edit_preserves_unrelated_rallies_across_renumbering_but_not_merged_context(self):
        old=[dict(id=1,start_t=0,end_t=1,hit_frames=[0],confirmed_winner='A'),
             dict(id=2,start_t=4,end_t=5,hit_frames=[120],confirmed_winner='B')]
        new=[dict(id=1,hit_frames=[0]),dict(id=3,hit_frames=[120])]
        restored=preserve_rally_confirmations(old,new,[.5])
        self.assertNotIn('confirmed_winner',restored[0]);self.assertEqual(restored[1]['confirmed_winner'],'B')
        self.assertNotIn('confirmed_winner',preserve_rally_confirmations(old,[dict(id=1,hit_frames=[0,120])],[.5])[0])
    def test_line_touch_is_in_during_rally_including_kitchen_line(self):
        for xy in ((0,2),(COURT_W,2),(2,0),(2,COURT_L),(2,NVZ_Y0)):
            self.assertEqual(landing_rule(xy,'rally')['verdict'],'IN')

    def test_serve_kitchen_line_out_and_center_baseline_lines_in(self):
        self.assertEqual(landing_rule((2,NVZ_Y0),'serve','near','left')['verdict'],'OUT')
        self.assertEqual(landing_rule((4,NVZ_Y1),'serve','far','right')['verdict'],'OUT')
        for xy in ((COURT_W/2,1),(2,0)):
            self.assertEqual(landing_rule(xy,'serve','near','left')['verdict'],'IN')
        self.assertEqual(landing_rule((4,2),'serve','near','left')['verdict'],'OUT')
        self.assertEqual(landing_rule((2,10),'serve','near','left')['verdict'],'OUT')
        self.assertEqual(landing_rule((2,2),'serve')['verdict'],'REVIEW')
        self.assertEqual(landing_rule((2,NVZ_Y0),'unknown')['verdict'],'REVIEW')
        self.assertEqual(landing_rule((COURT_W/2+.02,1),'serve','near','left')['verdict'],'IN')
        self.assertEqual(landing_rule((COURT_W/2-.02,1),'serve','near','right')['verdict'],'IN')

    def test_verified_footprint_handles_corner_and_kitchen_line_contact(self):
        self.assertEqual(landing_rule((-.015,-.015),contact_radius=.02)['verdict'],'OUT')
        self.assertEqual(landing_rule((-.01,2),contact_radius=.02)['verdict'],'IN')
        self.assertEqual(landing_rule((2,NVZ_Y0-.01),'serve','near','left',contact_radius=.02)['verdict'],'OUT')
        self.assertEqual(landing_rule((float('nan'),2))['verdict'],'REVIEW')

    def test_uncertainty_cannot_turn_near_line_into_certain_out(self):
        self.assertEqual(landing_rule((-.01,2),uncertainty=.06)['verdict'],'REVIEW')
        self.assertEqual(landing_rule((-.3,2),uncertainty=.06)['verdict'],'OUT')

    def test_one_in_bounce_is_not_a_point_or_rally_win(self):
        r=rally_outcomes([hit(),bounce(15)])
        self.assertIsNone(r[0]['winner']);self.assertEqual(r[0]['status'],'incomplete')

    def test_second_bounce_outside_does_not_make_original_in_shot_out(self):
        r=rally_outcomes([hit(),bounce(15),bounce(35,(-1,11),'OUT')])
        self.assertEqual(r[0]['winner'],'A');self.assertEqual(r[0]['reason'],'double_bounce')

    def test_first_landing_out_loses_rally_for_hitter(self):
        self.assertEqual(rally_outcomes([hit(),bounce(15,(-1,10),'OUT')])[0]['winner'],'B')
        self.assertEqual(rally_outcomes([hit(),bounce(15,(2,1),'IN')])[0]['winner'],'B')

    def test_airborne_and_uncertain_turns_do_not_award_rally(self):
        e=bounce(15);e['ground_contact']='unconfirmed'
        self.assertIsNone(rally_outcomes([hit(),e,bounce(30)])[0]['winner'])
        e=bounce(15);e['ground_contact']='rejected'
        self.assertIsNone(rally_outcomes([hit(),e])[0]['winner'])

    def test_serve_and_return_must_each_bounce_before_volley(self):
        serve=hit(0,shot_kind='serve',serve_confirmed=True)
        receiver=hit(10,'P3',(2,10))
        self.assertEqual(rally_outcomes([serve,receiver])[0]['winner'],'A')
        events=[serve,bounce(8),hit(15,'P3',(2,10)),hit(22,'P1',(2,2))]
        r=rally_outcomes(events)[0]
        self.assertEqual(r['winner'],'B');self.assertEqual(r['rule'],'10.A.2')

    def test_side_out_only_server_wins_a_point_and_first_rotation_has_one_server(self):
        r=score_confirmed_rallies([{'id':1,'confirmed_winner':'B'},{'id':2,'confirmed_winner':'B'},
                                  {'id':3,'confirmed_winner':'A'}],'A','doubles')
        self.assertEqual(r['rallies'][0]['status'],'side_out')
        self.assertEqual(r['rallies'][0]['scores'],{'A':0,'B':0})
        self.assertEqual(r['scores'],{'A':0,'B':1})
        self.assertEqual(r['rallies'][2]['status'],'second_server')

    def test_unconfirmed_rally_breaks_service_knowledge_and_never_scores(self):
        r=score_confirmed_rallies([{'id':1,'winner':'A'},{'id':2,'confirmed_winner':'A'}],'A')
        self.assertEqual(r['scores'],{'A':0,'B':0});self.assertIsNone(r['serving_team'])
        self.assertEqual(score_confirmed_rallies([],'B')['scores'],{'A':0,'B':0})

    def test_game_requires_two_point_lead_and_stops_after_winning_point(self):
        winners=['A']*10+['B']+['B']*10+['A']+['A','A','B']
        rallies=[{'id':i,'confirmed_winner':winner} for i,winner in enumerate(winners)]
        almost=score_confirmed_rallies(rallies[:-2],'A','singles')
        self.assertEqual(almost['scores'],{'A':11,'B':10});self.assertIsNone(almost['game_winner'])
        result=score_confirmed_rallies(rallies,'A','singles')
        self.assertEqual(result['scores'],{'A':12,'B':10});self.assertEqual(result['game_winner'],'A')
        self.assertEqual(result['rallies'][-1]['status'],'game_finished')


class GroundTests(unittest.TestCase):
    def sample(self,distance,color=180):
        img=np.full((100,100,3),color,np.uint8)
        cv2.circle(img,(50,50),3,(0,240,240),-1)
        cv2.circle(img,(50+distance,50),2,(30,30,30),-1)
        return ball_shadow(img,(50,50))

    def test_shadow_must_converge_and_separate_not_stay_beside_ball(self):
        self.assertEqual(shadow_contact_evidence([self.sample(12),self.sample(5),self.sample(12)]),'confirmed')
        self.assertEqual(shadow_contact_evidence([self.sample(18)]*3),'airborne')
        self.assertEqual(shadow_contact_evidence([self.sample(5)]*3),'unconfirmed')
        self.assertEqual(shadow_contact_evidence([None,self.sample(5),None]),'unconfirmed')
        green=(60,180,80)
        self.assertEqual(shadow_contact_evidence([self.sample(12,green),self.sample(5,green),self.sample(12,green)]),'confirmed')

    def test_half_volley_does_not_erase_a_proven_floor_bounce_and_cache_avoids_video_rescan(self):
        samples={8:self.sample(12),10:self.sample(5),12:self.sample(12)}
        event=bounce(10);event['image_xy']=[50,50]
        with patch('pickvar.ground_contact.cv2.VideoCapture',side_effect=AssertionError('Frames already analyzed')):
            verified=verify_ground_contacts('/tmp/unreadable',[event,hit(11)],[],{},30,'side',samples)
        self.assertEqual(verified[0]['ground_contact'],'confirmed')

    def test_airborne_turn_near_torso_cannot_be_presented_as_floor_contact(self):
        event=bounce(10);event['image_xy']=[50,50]
        result=verify_ground_contacts('/tmp/unreadable',[event],[],{10:[{'bbox':[30,30,80,150]}]},30,'side',{})[0]
        self.assertEqual(result['ground_contact'],'rejected');self.assertNotIn('verdict',result)

    def test_top_pipeline_can_call_a_far_half_landing_with_visual_ground_proof(self):
        from pickvar.pipeline import analyze_camera
        from pickvar.config import load_config
        cfg=load_config();cfg['analyze']['write_preview']=False;cfg['analyze']['reuse_identical_frames']=False
        cfg['cameras']['top'] = {'view': 'topdown'}
        base,h=overhead_paint();ground=h.court_to_image([[1.8,11]])[0]
        images=[];points=[]
        for f in range(36):
            point=ground+np.array([0,(f-15)*(6 if f<=15 else 4)])
            image=base.copy();x,y=np.rint(point).astype(int)
            cv2.circle(image,(x,y),3,(0,240,240),-1)
            distance=5 if f==15 else 12
            cv2.circle(image,(x+distance,y),2,(20,20,20),-1)
            images.append(image);points.append([(float(x),float(y),.95)])
        detector=MagicMock(side_effect=points);detector.recover.return_value=[];detector.note='measured synthetic ball'
        cap=MagicMock();cap.read.side_effect=[(True,image) for image in images];cap.get.side_effect=[1000*f/30 for f in range(36)]
        with patch('pickvar.pipeline.video_info',return_value={'fps':30,'n_frames':36,'width':720,'height':1280}),patch('pickvar.pipeline.cv2.VideoCapture',return_value=cap),patch('pickvar.pipeline.BallDetector',return_value=detector):
            r=analyze_camera('/tmp/nonexistent_top_floor.webm','top',cfg,use_pose=False)
        event=next(e for e in r['events'] if e['type']=='bounce')
        self.assertEqual(event['ground_contact'],'confirmed')
        self.assertEqual(event['court_scope'],'far');self.assertEqual(event['verdict'],'IN')
        self.assertEqual(r['meta']['near_court_status']['scope'],'full')


class CameraTests(unittest.TestCase):
    def test_consistent_geometry_overrides_wrong_camera_without_filename_lookup(self):
        capture=MagicMock();capture.get.return_value=30;capture.read.return_value=(True,np.zeros((10,10,3),np.uint8))
        with patch('pickvar.camera_view.cv2.VideoCapture',return_value=capture),patch('pickvar.camera_view.camera_from_frame',side_effect=[('top',.95),('top',.9),(None,0)]):
            camera,selection=resolve_camera('/tmp/never-seen-before.mp4','side')
        self.assertEqual(camera,'top');self.assertTrue(selection['corrected'])

    def test_intro_without_court_is_skipped_before_deciding_camera(self):
        capture=MagicMock();capture.get.return_value=30;capture.read.return_value=(True,np.zeros((10,10,3),np.uint8))
        with patch('pickvar.camera_view.cv2.VideoCapture',return_value=capture),patch('pickvar.camera_view.camera_from_frame',side_effect=[(None,0)]*3+[('top',.95),('top',.9)]):
            camera,selection=resolve_camera('/tmp/new-intro.mp4','auto')
        self.assertEqual(camera,'top');self.assertEqual(selection['evidence'],'court_geometry')

    def test_unresolved_frame_does_not_claim_camera_correction(self):
        self.assertIsNone(camera_from_frame(np.zeros((450,800,3),np.uint8))[0])

    def test_overhead_parallel_lines_and_perspective_court_stay_distinct(self):
        base=court_test_helpers.NearCourtTests()
        self.assertEqual(camera_from_frame(base.painted((100,110,105)))[0],'side')
        image,_=overhead_paint()
        self.assertEqual(camera_from_frame(image)[0],'top')


if __name__=='__main__':unittest.main()
