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

    def test_static_background_still_refreshes_paint_without_resetting_ball(self):
        cfg=load_config()
        cfg['analyze'].update(stream_multi_ball=True,live_static_check_s=1.,
                              court_background_hold=True,ball_side_recovery=False)
        detector=MagicMock(return_value=[])
        pose=MagicMock(return_value=[])
        pose.track.return_value=[]
        engine=FrameStreamAnalyzer(cfg,'side','doubles',LiveEventSummary,lambda *a:{},lambda _: (detector,pose))
        frame=np.zeros((360,640,3),np.uint8)
        def submit(t):
            return engine.process(dict(time=t,fps=30,epoch=0,sequence=round(t*30)+1),frame)
        with patch('pickvar.primary_view.detect_court_from_lines',return_value=None):
            submit(0.)
        corners=[[220,90],[420,90],[550,320],[90,320]]
        engine.static_court=dict(corners=corners)
        engine.static_check_t=0.
        engine.primary.background=MagicMock()
        engine.primary.background.verify.return_value={'verified':True,'displacement_px':0.}
        engine.primary.accepted=True
        submit(.5)
        previous=engine.live_engine
        corrected=[[x+3,y] for x,y in corners]
        with patch.object(engine.primary,'update',return_value=True) as gate, \
             patch.object(engine.near,'update',return_value=(dict(corners=corrected),True)) as fit:
            result=submit(1.)
        gate.assert_called_once()
        fit.assert_called_once()
        self.assertIs(engine.live_engine,previous)
        self.assertEqual(result['annotation']['court_corners'],corrected)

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
