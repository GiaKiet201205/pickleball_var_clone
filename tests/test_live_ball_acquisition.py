import unittest
from unittest.mock import MagicMock,patch
import numpy as np
from pickvar.tracker import BallTracker


class IrregularLiveAcquisitionTests(unittest.TestCase):
    def test_two_nonconsecutive_source_frames_confirm_ball_at_correct_velocity(self):
        tracker=BallTracker(acquire_confirm=2,acquire_min_conf=.1,acquire_max_gap=13.5)
        self.assertIsNone(tracker.update(0.,[(100.,150.,.8)]))
        p=tracker.update(4.2,[(142.,150.,.8)],dt=4.2)
        self.assertEqual(p['state'],'det')
        self.assertAlmostEqual(tracker.kf.s[2],10.)
        p=tracker.update(7.5,[(175.,150.,.8)],dt=3.3)
        self.assertEqual(p['state'],'det')
        self.assertAlmostEqual(tracker.kf.s[2],10.)

    def test_three_irregular_observations_use_actual_time(self):
        tracker=BallTracker(acquire_confirm=3,acquire_max_gap=13.5)
        self.assertIsNone(tracker.update(0.,[(100.,150.,.8)]))
        self.assertIsNone(tracker.update(2.4,[(124.,150.,.8)],dt=2.4))
        p=tracker.update(9.,[(190.,150.,.8)],dt=6.6)
        self.assertEqual(p['state'],'det')
        self.assertAlmostEqual(tracker.kf.s[2],10.)

    def test_large_gap_and_static_detections_cannot_confirm(self):
        tracker=BallTracker(acquire_confirm=2,acquire_max_gap=13.5)
        self.assertIsNone(tracker.update(0.,[(100.,150.,.8)]))
        self.assertIsNone(tracker.update(20.,[(150.,150.,.8)],dt=20.))
        self.assertIsNone(tracker.update(24.,[(150.,150.,.8)],dt=4.))

    def test_offline_still_requires_consecutive_frames(self):
        tracker=BallTracker(acquire_confirm=2)
        self.assertIsNone(tracker.update(0,[(100.,150.,.8)]))
        self.assertIsNone(tracker.update(3,[(130.,150.,.8)]))
        self.assertEqual(tracker.update(4,[(140.,150.,.8)])['state'],'det')

    def test_missing_court_does_not_disable_ball_or_create_landing_calls(self):
        from pickvar.streaming import FrameStreamAnalyzer
        from pickvar.config import load_config
        from backend.app.main import LiveEventSummary
        cfg=load_config()
        cfg['analyze'].update(stream_ball_without_court=True,ball_local_recovery=False,ball_model_roi_recovery=False)
        ball=MagicMock(return_value=[(100.,150.,.8)])
        pose=MagicMock(return_value=[]);pose.track.return_value=[]
        engine=FrameStreamAnalyzer(cfg,'side','doubles',LiveEventSummary,lambda *args:{},lambda _: (ball,pose))
        frame=np.zeros((360,640,3),np.uint8)
        with patch('pickvar.primary_view.detect_court_from_lines',return_value=None):
            for i,t in enumerate((0.,.1,.23)):
                ball.return_value=[(100.+i*12,150.,.8)]
                out=engine.process(dict(time=t,fps=30,epoch=0,sequence=i+1),frame)
            self.assertEqual(ball.call_count,3)
            self.assertEqual(out['annotation']['ball_state'],'det')
            self.assertFalse(out['annotation']['primary_view']['accepted'])
            self.assertTrue(out['annotation']['ball_independent'])
            self.assertEqual(out['events_delta'],[])
            self.assertEqual(out['provisional_events'],[])
            self.assertEqual(len(engine.raw),0)


if __name__=='__main__':unittest.main()
