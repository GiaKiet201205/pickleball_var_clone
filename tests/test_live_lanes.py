"""Latency isolation and dense evidence transfer without loading inference weights."""
import asyncio
import threading
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from backend.app import main as api
from pickvar.config import load_config
from pickvar.streaming import FrameStreamAnalyzer
from test_frame_stream import header, packet


class LiveLaneTests(unittest.TestCase):
    def analyzer(self, lane):
        cfg=load_config();cfg['cameras']['top']={'view':'topdown'}
        cfg['analyze'].update(stream_lane=lane,stream_multi_ball=True,stream_ball_without_court=True)
        detector=MagicMock(return_value=[]);pose=MagicMock(return_value=[])
        summary=MagicMock();summary.event_log=[];summary.provisional_events=[]
        summary.limits.return_value=(30,180)
        engine=FrameStreamAnalyzer(cfg,'top','doubles',lambda:summary,lambda *a:{},lambda _:(detector,pose))
        return engine,detector,pose,summary

    def test_ball_ack_does_not_run_court_pose_or_summary(self):
        engine,detector,pose,summary=self.analyzer('ball')
        with patch('pickvar.near_court.NearCourtTracker.update',side_effect=AssertionError('court on fast lane')):
            result=engine.process(header(1),np.zeros((90,160,3),np.uint8))
        self.assertEqual(result['lane'],'ball')
        detector.assert_called_once();pose.assert_not_called();summary.update.assert_not_called()
        self.assertNotIn('snapshot',result);self.assertNotIn('players',result['annotation'])
        self.assertEqual(result['_scene_packet']['sample'],0)

    def test_scene_consumes_dense_ball_clock_without_a_second_detector_call(self):
        engine,detector,pose,summary=self.analyzer('scene')
        frame=np.zeros((90,160,3),np.uint8)
        def work(f,epoch=0):
            raw=[dict(f=k,t=k/30,x=30+k,y=40,conf=.9,state='det',seg=1) for k in range(f+1)]
            evidence=dict(sample=f,sample_fps=30.,point=raw[-1],raw=raw,detections=[(30+f,40,.9)],
                          clock={k:dict(time=k/30,frame=k) for k in range(f+1)},engine_events=[])
            return dict(header(f/30,epoch),_ball_packet=evidence)
        with patch('pickvar.near_court.NearCourtTracker.update',return_value=(None,False)):
            engine.process(work(0),frame);result=engine.process(work(10),frame)
        detector.assert_not_called()
        self.assertEqual(len(engine.raw),11);self.assertEqual(len(engine.clock),11)
        self.assertEqual(engine.spans,[dict(start=0,end=10,scene_id=0)])
        self.assertEqual(result['annotation']['frame'],10)
        self.assertEqual(len(summary.update.call_args.args[0]),11)

    def test_slow_scene_worker_cannot_block_next_ball_ack(self):
        image=np.zeros((30,40,3),np.uint8)
        started=threading.Event();release=threading.Event()
        class Analyzer:
            def __init__(self,cfg,*args):self.lane=cfg['analyze']['stream_lane']
            def process(self,h,frame):
                if self.lane=='scene':
                    started.set()
                    if not release.wait(3):raise AssertionError('ball response waited for scene')
                    return dict(epoch=h['epoch'],annotation={},_scene_context={})
                return dict(type='frame_result',epoch=h['epoch'],sequence=h['sequence'],annotation={'time':h['time']},_scene_packet={})
        class Socket:
            def __init__(self):self.received=0;self.acks=[]
            async def accept(self):pass
            async def receive_json(self):return dict(camera='side',mode='doubles')
            async def receive(self):
                self.received+=1
                if self.received==2:
                    for _ in range(200):
                        if started.is_set():break
                        await asyncio.sleep(.005)
                    assert started.is_set()
                if self.received>2:return dict(type='websocket.disconnect')
                return dict(type='websocket.receive',bytes=packet(header(self.received/30),image))
            async def send_json(self,result):
                if result['type']=='frame_result':
                    self.acks.append(result)
                    if len(self.acks)==2:
                        assert started.is_set() and not release.is_set()
                        release.set()
        socket=Socket()
        class ExecutorBridge:
            async def run_in_executor(self,pool,fn):
                # Poll real worker futures: restricted test sandboxes cannot
                # wake asyncio through its cross-thread socket pair.
                future=pool.submit(fn)
                while not future.done():await asyncio.sleep(.001)
                return future.result()
        try:
            with patch('pickvar.streaming.FrameStreamAnalyzer',Analyzer), \
                 patch.object(api.asyncio,'get_running_loop',return_value=ExecutorBridge()):
                asyncio.run(api.live_frames(socket))
        finally:release.set()
        self.assertEqual(len(socket.acks),2)


if __name__=='__main__':unittest.main()
