import unittest
from unittest.mock import MagicMock,patch
import numpy as np

from pickvar.detectors import BallDetector
from pickvar.streaming import FrameStreamAnalyzer
from pickvar.config import load_config
from backend.app.main import LiveEventSummary


class LiveV2IntegrationTests(unittest.TestCase):
    def detector(self):
        d=BallDetector.__new__(BallDetector)
        d.imgsz=1280;d.conf=.05;d._last_sizes=[]
        d._predict=MagicMock(return_value=[(40.,50.,.06)])
        return d

    def test_roi_keeps_weak_candidates_and_no_second_inference(self):
        d=self.detector()
        engine=MagicMock();engine.predict_roi.return_value=(640.,360.,160.)
        engine.tracker.tracks=[]
        frame=np.zeros((720,1280,3),np.uint8)
        out=d.scheduled_live_frame(frame,engine)
        self.assertEqual(d._predict.call_count,1)
        self.assertEqual(d._predict.call_args.args[1],512)
        self.assertEqual(out[0],(520.,250.,.06))

    def test_missing_ball_search_is_one_crop_until_global_pass(self):
        d=self.detector()
        engine=MagicMock();engine.predict_roi.return_value=None
        frame=np.zeros((720,1280,3),np.uint8)
        for _ in range(3):
            d._predict.reset_mock()
            d.scheduled_live_frame(frame,engine)
            self.assertEqual(d._predict.call_count,1)
            self.assertEqual(d._predict.call_args.args[1],512)
        d._predict.reset_mock()
        d.scheduled_live_frame(frame,engine,global_due=True)
        self.assertEqual(d._predict.call_count,1)
        self.assertEqual(d._predict.call_args.args[1],1280)

    def test_global_scan_cannot_starve_roi_even_when_source_is_sparse(self):
        class Detector:
            def __init__(self):self.calls=[]
            def scheduled_live_frame(self,frame,engine,global_due=False,**kw):
                self.calls.append(global_due)
                self.live_ball_path='full_frame' if global_due else 'search_tile'
                return []
        detector=Detector();pose=MagicMock(return_value=[])
        cfg=load_config()
        cfg['cameras']['top']={'view':'topdown'}
        cfg['analyze'].update(stream_multi_ball=True,live_full_ball_interval_s=.25,
                              ball_local_recovery=False,ball_model_roi_recovery=False)
        engine=FrameStreamAnalyzer(cfg,'top','doubles',LiveEventSummary,lambda *a:{},lambda _: (detector,pose))
        frame=np.zeros((90,160,3),np.uint8)
        with patch('pickvar.near_court.NearCourtTracker.update',return_value=(None,False)), \
             patch('pickvar.streaming.time.perf_counter',side_effect=iter(range(1000))):
            for i in range(7):
                result=engine.process(dict(time=i*.3,fps=30,epoch=0,sequence=i+1),frame)
        self.assertEqual(detector.calls,[True,False,False,True,False,False,True])
        self.assertEqual(result['ball_diagnostics']['global_passes'],3)
        self.assertEqual(result['ball_diagnostics']['search_passes'],4)


if __name__=='__main__':unittest.main()
