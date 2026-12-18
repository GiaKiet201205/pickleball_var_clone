"""Source images reproduce the user's main camera vs the 00:52 lateral cut."""
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch,MagicMock
import cv2
import numpy as np
from pickvar.primary_view import PrimaryViewGate,restrict_events_to_scenes
from pickvar.automatic_calls import consolidate_floor_contacts,apply_play_faults,infer_shot_context
from pickvar.near_court import NearCourtTracker
from tests.test_rules_and_ground import hit,bounce

FIXTURES=Path(__file__).parent/'fixtures'


class PrimaryViewTests(unittest.TestCase):
    def test_real_baseline_accepted_and_52_second_lateral_excluded_then_main_returns(self):
        cv2.setNumThreads(2)
        main=cv2.imread(str(FIXTURES/'baseline_court_30.jpg'))
        lateral=cv2.imread(str(FIXTURES/'side_on_court_52.jpg'))
        gate=PrimaryViewGate(60)
        self.assertTrue(gate.update(1800,main))
        before=gate.scene_id
        self.assertFalse(gate.update(3120,lateral))
        self.assertNotEqual(gate.scene_id,before)
        self.assertTrue(gate.update(4200,main))


    def test_new_stable_baseline_geometry_is_reacquired(self):
        frame=np.full((240,320,3),80,np.uint8)
        first=np.array([[.1,.2],[.9,.2],[.1,.9],[.9,.9]])*np.array([320,240])
        second=np.array([[.2,.12],[.8,.12],[.2,.82],[.8,.82]])*np.array([320,240])
        gate=PrimaryViewGate(30);gate.interval=1
        def detected(corners):
            return SimpleNamespace(corners=corners,supports={})
        self.assertTrue(gate.update(0,frame,detected(first)))
        self.assertTrue(gate.update(1,frame,detected(second)))
        self.assertTrue(gate.update(2,frame,detected(second)))
        self.assertTrue(gate.update(3,frame,detected(second)))
        np.testing.assert_allclose(gate.reference,second/np.array([320,240]))
        self.assertEqual(gate.reacquire_hits,0)

    def test_single_inconsistent_court_detection_does_not_reanchor(self):
        frame=np.full((240,320,3),80,np.uint8)
        first=np.array([[.1,.2],[.9,.2],[.1,.9],[.9,.9]])*np.array([320,240])
        second=np.array([[.2,.12],[.8,.12],[.2,.82],[.8,.82]])*np.array([320,240])
        gate=PrimaryViewGate(30);gate.interval=1
        def detected(corners):
            return SimpleNamespace(corners=corners,supports={})
        gate.update(0,frame,detected(first))
        gate.update(1,frame,detected(second))
        gate.update(2,frame,detected(first))
        np.testing.assert_allclose(gate.reference,first/np.array([320,240]))
        self.assertEqual(gate.reacquire_hits,0)

    def test_top_always_keeps_full_court_instead_of_baseline_gate(self):
        gate=PrimaryViewGate(30,'topdown')
        self.assertTrue(gate.update(0,np.zeros((320,180,3),np.uint8)))
        self.assertEqual(NearCourtTracker(30,view='topdown').scope,'full')

    def test_bad_paint_fit_without_camera_cut_can_hold_main_view_briefly(self):
        main=cv2.imread(str(FIXTURES/'baseline_court_30.jpg'))
        gate=PrimaryViewGate(30);self.assertTrue(gate.update(0,main));gate.interval=1
        invalid=SimpleNamespace(corners=np.zeros((4,2)),supports={})
        with patch('pickvar.primary_view.detect_court_from_lines',return_value=invalid):
            self.assertTrue(gate.update(1,main))
            self.assertIsNone(gate.detected)
            self.assertFalse(gate.update(24,main))

    def test_cropped_or_black_cut_cannot_inherit_main_acceptance(self):
        main=cv2.imread(str(FIXTURES/'baseline_court_30.jpg'))
        gate=PrimaryViewGate(60);self.assertTrue(gate.update(0,main))
        self.assertFalse(gate.update(1,np.zeros_like(main)))

    def test_52_second_events_from_other_camera_removed_before_rules(self):
        events=[hit(1800),bounce(3117),bounce(3120),bounce(3130),hit(4200)]
        filtered=restrict_events_to_scenes(events,[dict(start=1800,end=2000,scene_id=1),dict(start=4200,end=4300,scene_id=3)])
        self.assertEqual([e['frame'] for e in filtered],[1800,4200])
        self.assertEqual([e['scene_id'] for e in filtered],[1,3])

    def test_duplicate_floor_estimates_do_not_become_double_bounce_fault(self):
        first=dict(bounce(100),ground_contact='estimated',image_xy=[300,400],floor_strength=2)
        duplicate=dict(first,frame=103,frame_exact=103.,t=103/30,image_xy=[303,400],floor_strength=4)
        events=consolidate_floor_contacts([hit(95),first,duplicate],[],30)
        self.assertEqual(len([e for e in events if e['type']=='bounce']),1)
        result=apply_play_faults(events)
        self.assertFalse(any(e.get('rule_reason')=='double_bounce' for e in result))

    def test_genuine_separate_bounces_are_preserved(self):
        a=dict(bounce(100),ground_contact='estimated',image_xy=[300,400])
        b=dict(bounce(115),ground_contact='estimated',image_xy=[320,400])
        self.assertEqual(len(consolidate_floor_contacts([a,b],[],30)),2)

    def test_cut_resets_rally_but_does_not_hide_next_real_bounce(self):
        a=dict(hit(100),scene_id=1);b=dict(bounce(110),scene_id=1)
        c=dict(bounce(116),scene_id=2)
        output=apply_play_faults([a,b,c])
        self.assertEqual(output[-1]['verdict'],'IN')
        self.assertFalse(output[-1].get('fault',False))

    def test_pipeline_skips_model_calls_and_keeps_original_timestamps_on_other_camera(self):
        from pickvar.pipeline import analyze_camera
        from pickvar.config import load_config
        cfg=load_config();cfg['analyze']['write_preview']=False;cfg['analyze']['side_court_scope']='near'
        main=cv2.imread(str(FIXTURES/'baseline_court_30.jpg'))
        lateral=cv2.imread(str(FIXTURES/'side_on_court_52.jpg'))
        cap=MagicMock();cap.read.side_effect=[(True,main),(True,lateral),(True,main)]
        cap.get.side_effect=[0.,1000/30,2000/30]
        detector=MagicMock(return_value=[]);detector.recover.return_value=[];detector.note='test'
        seen=[]
        def observe(f,ball,people,fps,info,*args):seen.append((f,info['primary_view']['accepted'],info['frame_time']))
        with patch('pickvar.pipeline.video_info',return_value=dict(fps=30,n_frames=3,width=960,height=540)), \
             patch('pickvar.pipeline.resolve_camera',return_value=('side',{})), \
             patch('pickvar.pipeline.cv2.VideoCapture',return_value=cap), \
             patch('pickvar.pipeline.BallDetector',return_value=detector):
            result=analyze_camera('/tmp/primary_view_test.webm','side',cfg,use_pose=False,on_frame=observe)
        self.assertEqual(detector.call_count,2)
        self.assertEqual([x[1] for x in seen],[True,False,True])
        self.assertAlmostEqual(seen[2][2],2/30)
        self.assertEqual(result['meta']['skipped_alternate_view_frames'],1)
        self.assertEqual(result['meta']['near_court_status']['scope'],'near')
        self.assertEqual([(s['start'],s['end']) for s in result['meta']['analysis_spans']],[(0,0),(2,2)])

    def test_hit_alone_has_no_landing_call(self):
        self.assertNotIn('verdict',apply_play_faults([hit(100)])[0])

    def test_lateral_intro_cannot_seed_the_main_camera_player_plane(self):
        from pickvar.pipeline import analyze_camera
        from pickvar.config import load_config
        from pickvar.player_scene import SidePlayerScene
        cfg=load_config();cfg['analyze']['write_preview']=False;cfg['analyze']['pose_stride']=1
        main=cv2.imread(str(FIXTURES/'baseline_court_30.jpg'))
        lateral=cv2.imread(str(FIXTURES/'side_on_court_52.jpg'))
        cap=MagicMock();cap.read.side_effect=[(True,lateral),(True,main)]
        cap.get.side_effect=[0.,1000/30]
        detector=MagicMock(return_value=[]);detector.recover.return_value=[];detector.note='test'
        pose=MagicMock();pose.scene=SidePlayerScene.from_frame(lateral)
        pose.tracker=SimpleNamespace(tracks={99:{}},previous_gray=np.zeros((10,10)))
        checked=[]
        def predict(frame,**kwargs):
            expected=SidePlayerScene.from_frame(main)
            np.testing.assert_allclose(pose.scene.corners,expected.corners,atol=1)
            self.assertTrue(pose._live_external_scene)
            self.assertEqual(pose.tracker.tracks,{})
            checked.append(True)
            return []
        pose.side_effect=predict
        with patch('pickvar.pipeline.video_info',return_value=dict(fps=30,n_frames=2,width=main.shape[1],height=main.shape[0])), \
             patch('pickvar.pipeline.resolve_camera',return_value=('side',{})), \
             patch('pickvar.pipeline.cv2.VideoCapture',return_value=cap), \
             patch('pickvar.pipeline.BallDetector',return_value=detector), \
             patch('pickvar.pipeline.PoseTracker',return_value=pose):
            result=analyze_camera('/tmp/lateral_intro.webm','side',cfg)
        self.assertEqual(checked,[True])
        pose.prepare_video.assert_not_called()
        self.assertEqual(result['meta']['skipped_alternate_view_frames'],1)
