import unittest
from unittest.mock import MagicMock,patch
import numpy as np
from pickvar.fixed_court import FixedCourtLock
from pickvar.court_detection import DetectedCourt


def court(dx=0,quality=.9,side_on=False):
    corners=np.float32([[350+dx,150],[850+dx,150],[1150+dx,680],[100+dx,680]])
    return DetectedCourt(corners,quality,dict(side_on=side_on),4.)


class FixedCourtTests(unittest.TestCase):
    def setUp(self):
        self.frame=np.zeros((720,1280,3),np.uint8)

    def test_warmup_and_stability_are_required_then_detector_stops(self):
        detect=MagicMock(return_value=court())
        lock=FixedCourtLock(warmup_s=20,stable_s=5,interval_s=.5,guard_s=0,detector=detect)
        for i in range(40):
            snapshot,changed=lock.update(i*.5,self.frame)
            self.assertIsNone(snapshot)
        snapshot,changed=lock.update(20,self.frame)
        self.assertTrue(changed)
        self.assertTrue(snapshot['court_locked'])
        self.assertEqual(snapshot['scope'],'full')
        self.assertTrue(lock.status()['locked'])
        count=detect.call_count
        detect.return_value=court(100)
        for t in (20.1,21,30,60,600):
            later,changed=lock.update(t,self.frame)
            self.assertIs(later,snapshot)
            self.assertFalse(changed)
        self.assertEqual(detect.call_count,count)
        self.assertEqual(snapshot['corners'],court().corners.tolist())

    def test_unstable_or_low_quality_court_does_not_lock(self):
        detect=MagicMock()
        lock=FixedCourtLock(warmup_s=2,stable_s=2,interval_s=.5,guard_s=0,detector=detect)
        for i in range(16):
            detect.return_value=court(80*(i%2))
            self.assertIsNone(lock.update(i*.5,self.frame)[0])
        for i in range(16,24):
            detect.return_value=court(quality=.5)
            self.assertIsNone(lock.update(i*.5,self.frame)[0])
        self.assertFalse(lock.status()['locked'])
        detect.return_value=court(side_on=True)
        self.assertIsNone(lock.update(12,self.frame)[0])

    def test_reset_discards_old_geometry_and_restarts_calibration(self):
        detect=MagicMock(return_value=court())
        lock=FixedCourtLock(warmup_s=2,stable_s=1,interval_s=.5,guard_s=0,detector=detect)
        for i in range(5):snapshot,_=lock.update(i*.5,self.frame)
        self.assertIsNotNone(snapshot)
        epoch=snapshot['geometry_epoch']
        lock.reset()
        self.assertIsNone(lock.snapshot)
        detect.return_value=court(40)
        for i in range(5):new,_=lock.update(30+i*.5,self.frame)
        self.assertNotEqual(new['geometry_epoch'],epoch)
        self.assertNotEqual(new['corners'],snapshot['corners'])

    def test_camera_guard_invalidates_but_never_warps_frozen_court(self):
        detect=MagicMock(return_value=court())
        lock=FixedCourtLock(warmup_s=1,stable_s=1,interval_s=.5,guard_s=4,detector=detect)
        lock.background=MagicMock()
        lock.background.descriptors=object()
        lock.background.verify.return_value=dict(verified=True,displacement_px=8.)
        for i in range(3):snapshot,_=lock.update(i*.5,self.frame)
        self.assertTrue(snapshot['court_locked'])
        count=detect.call_count
        new,changed=lock.update(5,self.frame)
        self.assertIsNone(new)
        self.assertTrue(changed)
        self.assertEqual(detect.call_count,count)
        self.assertFalse(lock.status()['locked'])


class FixedCourtStreamingTests(unittest.TestCase):
    def test_ball_starts_only_after_lock_and_old_court_detectors_are_never_called(self):
        from pickvar.streaming import FrameStreamAnalyzer
        from pickvar.config import load_config
        from backend.app.main import LiveEventSummary
        cfg=load_config()
        cfg['analyze'].update(stream_fixed_court=True,live_court_warmup_s=1.,
            live_court_stable_s=1.,stream_court_interval_s=.5,live_camera_guard_s=0.,
            ball_local_recovery=False,ball_model_roi_recovery=False)
        ball=MagicMock(return_value=[(600.,350.,.9)])
        pose=MagicMock(return_value=[])
        pose.track.return_value=[]
        engine=FrameStreamAnalyzer(cfg,'side','doubles',LiveEventSummary,lambda *args:{},
                                   lambda _: (ball,pose))
        frame=np.zeros((720,1280,3),np.uint8)
        def process(t):
            return engine.process(dict(time=t,fps=30,epoch=0,sequence=round(t*30)+1),frame)
        with patch('pickvar.fixed_court.detect_court_from_lines',return_value=court()) as detect, \
             patch('pickvar.near_court.NearCourtTracker.update',side_effect=AssertionError('legacy court update forbidden')), \
             patch('pickvar.primary_view.PrimaryViewGate.update',side_effect=AssertionError('legacy view detection forbidden')):
            for t in (0,.25,.5,.75):
                out=process(t)
                self.assertFalse(out['near_court_status']['locked'])
            self.assertEqual(ball.call_count,0)
            self.assertEqual(pose.call_count,0)
            first=process(1.)
            self.assertTrue(first['near_court_status']['locked'])
            frozen=first['annotation']['court_corners']
            count=detect.call_count
            for t in (1.1,1.2,1.3,1.4):
                out=process(t)
                self.assertEqual(out['annotation']['court_corners'],frozen)
            self.assertEqual(detect.call_count,count)
            self.assertEqual(ball.call_count,5)


if __name__=='__main__':unittest.main()
