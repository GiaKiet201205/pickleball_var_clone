import asyncio
import json
import struct
import unittest
from unittest.mock import MagicMock,patch
import cv2
import numpy as np
from pickvar.streaming import FrameStreamAnalyzer,decode_frame_packet
from pickvar.config import load_config
from backend.app import main as api


def header(t=0,epoch=0):return dict(time=t,fps=30,epoch=epoch,sequence=round(t*30)+1)

def packet(h,frame):
    encoded=json.dumps(h).encode();ok,jpeg=cv2.imencode('.jpg',frame);assert ok
    return struct.pack('<I',len(encoded))+encoded+jpeg.tobytes()


def fake_models(camera):
    ball=MagicMock(return_value=[(30.,40.,.95)]);ball.recover.return_value=[]
    pose=MagicMock(return_value=[])
    return ball,pose


class FrameStreamingTests(unittest.TestCase):
    def engine(self):
        cfg=load_config();cfg['analyze']['ball_local_recovery']=False
        # Legacy internal geometry coverage; public application is Side-only.
        cfg['cameras']['top']={'view':'topdown'}
        return FrameStreamAnalyzer(cfg,'top','doubles',api.LiveEventSummary,lambda *a:{},fake_models)

    def test_binary_packet_decodes_original_timestamp_and_pixels(self):
        frame=np.zeros((90,160,3),np.uint8);frame[20:25,40:45]=(0,255,255)
        h,decoded=decode_frame_packet(packet(header(12.5),frame))
        self.assertEqual(h['time'],12.5);self.assertEqual(decoded.shape,frame.shape)

    def test_bad_packet_or_nonfinite_source_timestamp_is_rejected(self):
        for value in (b'abc',struct.pack('<I',99999)+b'abc',packet(dict(header(),time=float('nan')),np.zeros((20,20,3),np.uint8))):
            with self.assertRaises((ValueError,OverflowError)):decode_frame_packet(value)

    def test_no_models_load_until_a_received_frame_and_no_video_reader_is_used(self):
        engine=self.engine();self.assertIsNone(engine.models)
        with patch('cv2.VideoCapture',side_effect=AssertionError('streaming must not scan a video')):
            data=engine.process(header(10),np.zeros((90,160,3),np.uint8))
        self.assertEqual(data['annotation']['time'],10)
        self.assertEqual(data['annotation']['frame'],300)
        self.assertEqual(data['annotation']['transport'],'frames')
        engine.models[0].prepare_video.assert_not_called();engine.models[1].prepare_video.assert_not_called()
        json.dumps(data)

    def test_sparse_input_starts_new_ball_segments_instead_of_inventing_impacts(self):
        engine=self.engine();frame=np.zeros((90,160,3),np.uint8)
        a=engine.process(header(1),frame);b=engine.process(header(3),frame)
        self.assertTrue(b['coverage_limited'])
        self.assertNotEqual(a['annotation']['ball_seg'],b['annotation']['ball_seg'])
        self.assertEqual(b['events_delta'],[]);self.assertEqual(b['provisional_events'],[])

    def test_fast_ball_uses_elapsed_source_frames_for_association(self):
        engine=self.engine();frame=np.zeros((90,700,3),np.uint8)
        observations=[]
        for t in (0,.05,.2,.3):
            if engine.models:engine.models[0].return_value=[(30+750*t,40.,.95)]
            result=engine.process(header(t),frame)
            observations.append(result['annotation'])
        self.assertTrue(all(a['ball_state']=='det' for a in observations))
        self.assertAlmostEqual(observations[-1]['ball'][0],255.)
        self.assertEqual(len({a['ball_seg'] for a in observations}),1)
        self.assertEqual(engine.tracker.last_measurement[0],9)

    def test_retired_id_keeps_history_but_does_not_duplicate_visible_player_slot(self):
        engine=self.engine();engine._configure('top');engine.labels={2:'P2'}
        engine.label_assigner=lambda *args:{1:'P1',3:'P2'}
        engine.models[1].return_value=[dict(id=i,bbox=[i*20,20,i*20+15,60],kpts=[],conf=.8,state='det') for i in (1,2,3)]
        result=engine.process(header(1),np.zeros((90,160,3),np.uint8))
        self.assertEqual([p['id'] for p in result['annotation']['players']],['P1','P2'])
        self.assertEqual(engine.labels[2],'P2')

    def test_browser_fps_estimate_changes_do_not_change_tracker_time_units(self):
        engine=self.engine();image=np.zeros((90,700,3),np.uint8)
        engine.process(header(0),image)
        for t,fps in ((.1,30),(.2,60),(.3,20)):
            engine.models[0].return_value=[(30+750*t,40.,.95)]
            engine.process(dict(header(t),fps=fps),image)
        self.assertAlmostEqual(engine.tracker.kf.s[2],25.)
        self.assertAlmostEqual(engine.tracker.last_measurement[0],9.)

    def test_irregular_frame_times_cannot_create_a_fake_speed_drop(self):
        from pickvar.events import detect_bounces_speed_drop,detect_side_ground_impulses
        times=[0,.067,.2,.267,.4,.467,.6,.667,.8,.867,1]
        points=[dict(f=f,x=100+80*t,y=200+120*t,t=t,state='det',seg=1) for f,t in enumerate(times)]
        self.assertEqual(detect_bounces_speed_drop(points,10,win=2),[])
        self.assertEqual(detect_side_ground_impulses(points,10,win=2),[])

    def test_ball_runs_each_frame_while_people_use_timed_updates(self):
        engine=self.engine();image=np.zeros((90,160,3),np.uint8)
        for t in (0,.033,.066,.101):engine.process(header(t),image)
        self.assertEqual(engine.models[0].call_count,4)
        self.assertEqual(engine.models[1].call_count,1)
        self.assertEqual(engine.models[1].track.call_count,3)
        self.assertEqual(len(engine.models),2)

    def test_seek_epoch_clears_temporal_evidence_without_scanning_skipped_range(self):
        engine=self.engine();frame=np.zeros((90,160,3),np.uint8)
        engine.process(header(10),frame);engine.process(header(1,epoch=1),frame)
        self.assertEqual(len(engine.raw),1);self.assertEqual(engine.review_until,10)
        self.assertEqual(engine.models[0].call_count,2)

    def test_repeated_paused_timestamp_is_not_counted_as_a_new_measurement(self):
        engine=self.engine();frame=np.zeros((90,160,3),np.uint8)
        engine.process(header(1),frame);result=engine.process(header(1),frame)
        self.assertTrue(result['ignored']);self.assertEqual(engine.models[0].call_count,1)

    def test_source_timestamp_offset_is_preserved_for_event_rules(self):
        from pickvar.events import timestamp_stream_events
        e=dict(type='bounce',frame_exact=4.,frame=4,t=.4)
        out=timestamp_stream_events([e],[],{f:30+f*.1 for f in range(8)},10)
        self.assertAlmostEqual(out[0]['t'],30.4)

    def test_constant_ball_speed_with_network_jitter_is_not_a_hit_or_floor_impulse(self):
        from pickvar.events import timestamp_stream_events
        from pickvar.automatic_calls import estimate_floor_contacts
        times=[0,.05,.1,.15,.2,.32,.44,.56,.68]
        ball=[dict(f=f,x=100+100*t,y=200.,t=t,state='det',seg=1) for f,t in enumerate(times)]
        hit=dict(type='hit',frame_exact=4.,frame=4,t=.4,angle_change=0)
        self.assertEqual(timestamp_stream_events([hit],ball,dict(enumerate(times)),10),[])
        reversed_times=[0,.1,.2,.3,.4,.46,.52,.58,.64]
        ball=[dict(f=f,x=100+100*t,y=200.,t=t,state='det',seg=1) for f,t in enumerate(reversed_times)]
        bounce=dict(type='bounce',frame_exact=4.,frame=4,t=.4,image_xy=[140,200],ground_contact='unconfirmed')
        self.assertNotEqual(estimate_floor_contacts([bounce],ball,10,'top')[0].get('ground_contact'),'estimated')

    def test_websocket_handshake_and_frame_processing_do_not_create_a_file_job(self):
        frame=np.zeros((30,40,3),np.uint8)
        class Socket:
            def __init__(self):self.output=[];self.messages=iter([dict(type='websocket.receive',bytes=packet(header(),frame)),dict(type='websocket.disconnect')])
            async def accept(self):pass
            async def receive_json(self):return dict(camera='side',mode='doubles')
            async def receive(self):return next(self.messages)
            async def send_json(self,message):self.output.append(message)
        socket=Socket();fake=MagicMock();fake.process.return_value=dict(type='frame_result',epoch=0,sequence=1,annotation={'time':0})
        before=set(api._jobs)
        async def direct(fn,*args):return fn(*args)
        with patch('pickvar.streaming.FrameStreamAnalyzer',return_value=fake),patch.object(api,'run_in_threadpool',side_effect=direct),patch.object(api,'analyze_camera',side_effect=AssertionError('no batch job')):
            asyncio.run(api.live_frames(socket))
        self.assertEqual([x['type'] for x in socket.output],['ready','frame_result'])
        self.assertEqual(set(api._jobs),before);self.assertEqual(fake.process.call_count,1)


class InferenceWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_work_stays_on_same_thread_while_http_tasks_run(self):
        import threading
        class Loop:
            async def run_in_executor(self,pool,work):
                self.pool=pool
                return pool.submit(work).result(timeout=3)
        loop=Loop()
        # Unit sandbox cannot wake asyncio through a cross-thread socket.
        # Keep real executor work, replace only that event-loop wake-up bridge.
        with patch.object(api.asyncio,'get_running_loop',return_value=loop):
            first=await api.run_in_threadpool(threading.get_ident)
            await asyncio.gather(*(api.health() for _ in range(4)))
            second=await api.run_in_threadpool(threading.get_ident)
        self.assertIs(loop.pool,api._live_executor)
        self.assertEqual(first,second)
        self.assertNotEqual(first,threading.get_ident())


class AnchoredPixelObservationsTests(unittest.TestCase):
    def anchors(self):
        return (dict(f=1,t=1.,x=10.,y=20.,conf=.9,state='det',seg=1),dict(f=2,t=1.1,x=40.,y=20.,conf=.9,state='det',seg=1))
    def test_dense_pixels_require_agreement_with_both_model_anchors(self):
        from pickvar.streaming import anchored_pixel_samples
        a,b=self.anchors();pixels=[[1.,10,20],[1.033,20,20],[1.067,30,20],[1.1,40,20]]
        out=anchored_pixel_samples(pixels,a,b)
        self.assertEqual(len(out),2);self.assertTrue(1<out[0]['f']<out[1]['f']<2)
        self.assertEqual(out[0]['source'],'anchored_pixels')
        b['x']=100;self.assertEqual(anchored_pixel_samples(pixels,a,b),[])
    def test_agreeing_endpoints_do_not_validate_a_looping_middle_path(self):
        from pickvar.streaming import anchored_pixel_samples
        a,b=self.anchors()
        self.assertEqual(anchored_pixel_samples([[1,10,20],[1.033,180,20],[1.067,10,20],[1.1,40,20]],a,b),[])

    def test_forecast_reseed_invalid_or_discontinuous_pixels_cannot_create_contacts(self):
        from pickvar.streaming import anchored_pixel_samples
        a,b=self.anchors()
        for pixels in ([[1,10,20],[1.1,40,20],[1.05,20,20]],[[1,10,20],[1.05,float('nan'),20],[1.1,40,20]],'bad'):
            self.assertEqual(anchored_pixel_samples(pixels,a,b),[])
        pixels=[[1,10,20],[1.05,25,20],[1.1,40,20]]
        b['state']='pred';self.assertEqual(anchored_pixel_samples(pixels,a,b),[])
        b.update(state='det',seg=2);self.assertEqual(anchored_pixel_samples(pixels,a,b),[])


class EncodedDuplicateBallTests(unittest.TestCase):
    def test_duplicate_image_does_not_erase_velocity_or_double_next_speed(self):
        from pickvar.tracker import BallTracker
        tracker=BallTracker()
        tracker.update(0,[(100,100,.9)])
        tracker.update(1,[(120,100,.9)])
        tracker.update(1.5,[(120.5,100,.9)],dt=.5)
        self.assertAlmostEqual(tracker.kf.s[2],20.)
        tracker.update(2,[(140,100,.9)],dt=.5)
        self.assertAlmostEqual(tracker.kf.s[2],20.)
    def test_a_real_stop_eventually_clears_motion_instead_of_drifting(self):
        from pickvar.tracker import BallTracker
        tracker=BallTracker()
        tracker.update(0,[(100,100,.9)]);tracker.update(1,[(120,100,.9)])
        for f in range(2,7):tracker.update(f,[(120,100,.9)])
        self.assertEqual(tracker.kf.s[2],0.)


class RealtimeDetectorBudgetTests(unittest.TestCase):
    def detector(self):
        from pickvar.detectors import BallDetector
        ball=BallDetector.__new__(BallDetector)
        ball.imgsz=1280;ball.conf=.05;ball.tiles_enabled=True;ball.tile_imgsz=768
        ball.tile_overlap=.2;ball.tile_trigger_conf=.45;ball._last_sizes=[]
        ball._predict=MagicMock(return_value=[])
        return ball

    def test_missing_ball_limits_search_to_full_frame_and_one_tile(self):
        detector=self.detector();tracker=MagicMock();tracker.kf=None
        image=np.zeros((720,1280,3),np.uint8)
        for _ in range(6):
            detector._predict.reset_mock();detector.realtime_frame(image,tracker)
            self.assertEqual(detector._predict.call_count,2)
            self.assertEqual(detector._predict.call_args_list[0].args[1],1280)
            self.assertEqual(detector._predict.call_args_list[1].args[1],768)

    def test_tracked_ball_uses_crop_only_when_unambiguous(self):
        detector=self.detector();tracker=MagicMock();tracker.kf.s=np.array([200.,200.,0.,0.]);tracker.missed=0;tracker.current_dt=1.;tracker.gate_px=80
        detector._predict.return_value=[(80.,80.,.9)]
        result=detector.realtime_frame(np.zeros((720,1280,3),np.uint8),tracker)
        self.assertEqual(detector._predict.call_count,1)
        self.assertEqual(result[0][:2],(200.,200.))
        self.assertEqual(detector.live_ball_path,'measured_crop')

    def test_crop_miss_falls_back_without_four_tiles(self):
        detector=self.detector();tracker=MagicMock();tracker.kf.s=np.array([200.,200.,0.,0.]);tracker.missed=0;tracker.current_dt=1.;tracker.gate_px=80
        detector.realtime_frame(np.zeros((720,1280,3),np.uint8),tracker)
        self.assertEqual(detector._predict.call_count,2)
        self.assertEqual(detector.live_ball_path,'full_frame')
