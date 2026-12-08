"""Local rescans must return measured coordinates, never shift a forecast onto a ball."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.detectors import BallDetector

class RecoveryTests(unittest.TestCase):
    def test_recovery_proposes_yellow_green_and_small_white_balls_then_requires_model(self):
        for color in ((0,240,240),(130,240,160),(245,245,245)):
            detector=BallDetector.__new__(BallDetector)
            detector.background=np.full((200,200,3),(160,90,30),np.uint8)
            detector._filter_static=lambda frame,points:list(points)
            frame=detector.background.copy();cv2.circle(frame,(100,100),2,color,-1)
            detector._predict=MagicMock(return_value=[(48.,48.,.8)])
            found=detector._recover_motion(frame)
            self.assertTrue(any(abs(x-100)<1 and abs(y-100)<1 for x,y,_ in found),color)
            detector._predict=MagicMock(return_value=[])
            self.assertEqual(detector._recover_motion(frame),[])

    def test_large_white_body_patch_does_not_seed_small_white_ball_recovery(self):
        detector=BallDetector.__new__(BallDetector)
        detector.background=np.full((200,200,3),(160,90,30),np.uint8)
        detector._filter_static=lambda frame,points:list(points)
        detector._predict=MagicMock(return_value=[])
        frame=detector.background.copy();cv2.circle(frame,(100,100),10,(245,245,245),-1)
        self.assertEqual(detector._recover_motion(frame),[])
        detector._predict.assert_not_called()

    def test_existing_yellow_recovery_stays_first_and_green_floor_does_not_swallow_it(self):
        detector=BallDetector.__new__(BallDetector)
        detector.background=np.full((200,200,3),(60,160,80),np.uint8)
        detector._filter_static=lambda frame,points:list(points)
        detector._predict=MagicMock(return_value=[(48.,48.,.8)])
        frame=detector.background.copy()
        cv2.circle(frame,(100,100),3,(0,240,240),-1)
        cv2.circle(frame,(150,100),2,(245,245,245),-1)
        self.assertEqual(detector._recover_motion(frame),[(100.,100.,.8)])
        self.assertEqual(detector._predict.call_count,1)

    def test_ball_rescan_maps_crop_back_to_original_frame(self):
        detector=BallDetector.__new__(BallDetector)
        detector._predict=MagicMock(return_value=[(50.,60.,.8)])
        tracker=SimpleNamespace(kf=SimpleNamespace(s=np.array([200.,200.,0.,0.])),missed=0,gate_px=80)
        found=detector.recover(np.zeros((400,400,3),np.uint8),tracker,[])
        self.assertEqual(found,[(170.,180.,.8)])
        detector._predict.reset_mock()
        self.assertEqual(detector.recover(np.zeros((400,400,3),np.uint8),tracker,[(205,200,.9)]),[])
        detector._predict.assert_not_called()

    def test_ball_rescan_does_not_search_without_a_recent_anchor(self):
        detector=BallDetector.__new__(BallDetector);detector._predict=MagicMock()
        tracker=SimpleNamespace(kf=None,missed=0)
        self.assertEqual(detector.recover(np.zeros((400,400,3),np.uint8),tracker,[]),[])
        tracker.kf=SimpleNamespace(s=np.array([200,200,0,0]));tracker.missed=10
        self.assertEqual(detector.recover(np.zeros((400,400,3),np.uint8),tracker,[]),[])
        detector._predict.assert_not_called()

    def test_static_logo_is_filtered_but_a_changed_patch_remains_observable(self):
        detector=BallDetector.__new__(BallDetector)
        frame=np.zeros((100,100,3),np.uint8)
        detector._static_regions=[(50,50,(43,43,58,58),frame[43:58,43:58].astype(float))]
        self.assertEqual(detector._filter_static(frame,[(50,50,.9)]),[])
        changed=frame.copy();changed[47:54,47:54]=[0,255,255]
        self.assertEqual(detector._filter_static(changed,[(50,50,.9)]),[(50,50,.9)])
        self.assertEqual(detector._filter_static(frame,[(80,80,.9)]),[(80,80,.9)])

    def test_intro_fade_does_not_turn_a_stationary_logo_into_a_ball(self):
        detector=BallDetector.__new__(BallDetector)
        rng=np.random.default_rng(11)
        background=rng.integers(30,220,(100,100,3),dtype=np.uint8)
        detector.background=background;detector._static_regions=[]
        faded=(background.astype(float)*.5+10).astype(np.uint8)
        self.assertEqual(detector._filter_static(faded,[(50,50,.9)]),[])
        moving=background.copy();moving[46:55,46:55]=[0,255,255]
        self.assertEqual(detector._filter_static(moving,[(50,50,.9)]),[(50,50,.9)])


if __name__=='__main__':unittest.main()

class StreamBallCropTests(unittest.TestCase):
    def detector(self,outputs):
        d=BallDetector.__new__(BallDetector);d.conf=.15;d.imgsz=1536
        d._filter_static=lambda frame,points:list(points);d._predict=MagicMock(side_effect=outputs)
        return d
    def tracker(self):return SimpleNamespace(kf=SimpleNamespace(s=np.array([100.,100.,1.,1.])),missed=0,current_dt=1.)
    def test_strong_crop_is_current_measured_coordinates(self):
        d=self.detector([[(72.,72.,.9)]])
        self.assertEqual(d.stream_frame(np.zeros((220,220,3),np.uint8),self.tracker()),[(101.,101.,.9)])
        self.assertEqual(d.live_ball_path,'measured_crop');self.assertEqual(d._predict.call_args.args[1],512)
    def test_weak_crop_or_periodic_refresh_keeps_full_frame_fallback(self):
        d=self.detector([[(72.,72.,.2)],[(150.,160.,.9)]])
        self.assertEqual(d.stream_frame(np.zeros((220,220,3),np.uint8),self.tracker()),[(150.,160.,.9)])
        self.assertEqual(d.live_ball_path,'full_frame')
        d=self.detector([[(150.,160.,.9)]])
        d.stream_frame(np.zeros((220,220,3),np.uint8),self.tracker(),force_full=True)
        self.assertEqual(d._predict.call_count,1);self.assertEqual(d._predict.call_args.args[1],1536)



class BallImageMotionTests(unittest.TestCase):
    def test_round_ball_has_no_direction_but_a_clear_streak_does(self):
        from pickvar.ground_contact import ball_blur_axis
        frame=np.full((100,100,3),(90,100,80),np.uint8)
        cv2.circle(frame,(50,50),4,(0,240,240),-1)
        self.assertIsNone(ball_blur_axis(frame,[50,50]))
        frame[:]=(90,100,80);cv2.ellipse(frame,(50,50),(12,2),0,0,360,(0,240,240),-1)
        axis=ball_blur_axis(frame,[50,50])
        self.assertIsNotNone(axis);self.assertGreater(abs(axis['axis'][0]),.95)
