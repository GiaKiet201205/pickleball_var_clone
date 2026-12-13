import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock
import numpy as np
from pickvar.detectors import BallDetector


class BallRoiTests(unittest.TestCase):
    def test_weak_nearby_detection_does_not_block_neural_rescan(self):
        detector=BallDetector.__new__(BallDetector)
        detector.conf=.05;detector.model_roi_only=True
        detector._filter_static=lambda frame,points:points
        def predict(frame,size):
            detector._last_sizes=[(50.,60.,3.)]
            return [(50.,60.,.8)]
        detector._predict=MagicMock(side_effect=predict)
        tracker=SimpleNamespace(kf=SimpleNamespace(s=np.array([200.,200.,0.,0.])),missed=0,gate_px=80)
        image=np.zeros((400,400,3),np.uint8)
        self.assertEqual(detector.recover(image,tracker,[(205,200,.1)]),[(170.,180.,.8)])
        self.assertEqual(detector.radius_at([170,180]),3.)
        self.assertIsNone(detector.radius_at([200,200]))
        detector._predict.reset_mock()
        self.assertFalse(detector.recover(image,tracker,[(205,200,.8)]))
        detector._predict.assert_not_called()

    def test_model_only_recovery_does_not_seed_from_color_without_track(self):
        detector=BallDetector.__new__(BallDetector);detector.model_roi_only=True
        detector._recover_motion=MagicMock()
        self.assertFalse(detector.recover(np.zeros((40,40,3),np.uint8),SimpleNamespace(kf=None,missed=0),[]))
        detector._recover_motion.assert_not_called()

    def test_tile_size_metadata_stays_in_source_coordinates(self):
        detector=BallDetector.__new__(BallDetector)
        detector.configure_ball_search({'ball_tiles':True})
        detector.imgsz=1536
        count=0
        def predict(frame,size):
            nonlocal count
            count+=1
            detector._last_sizes=[] if count==1 else [(10.,20.,2.)]
            return [] if count==1 else [(10.,20.,.8)]
        detector._predict=predict
        points=detector.model_candidates(np.zeros((100,200,3),np.uint8))
        self.assertEqual(len(points),4)
        self.assertEqual(detector.radius_at([90,60]),2.)
        self.assertEqual(detector.radius_at([10,20]),2.)
