"""Replacing an upload must release the worker and discard obsolete queued jobs."""
import asyncio
import tempfile
import threading
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import MagicMock,patch
import numpy as np
from fastapi import BackgroundTasks,UploadFile
from backend.app import main as api
from pickvar.cancellation import AnalysisCancelled
from pickvar.config import load_config


class AnalysisQueueTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.jobs=dict(api._jobs);self.sequences=dict(api._client_sequences)
        api._jobs.clear();api._client_sequences.clear()

    def tearDown(self):
        for job in api._jobs.values():
            path=job.get('_video_path')
            if path:path.unlink(missing_ok=True)
        api._jobs.clear();api._jobs.update(self.jobs)
        api._client_sequences.clear();api._client_sequences.update(self.sequences)

    async def upload(self,sequence,client='queue-test-client'):
        f=tempfile.SpooledTemporaryFile(max_size=1024);f.write(b'video fixture');f.seek(0)
        return await api.upload_video(BackgroundTasks(),camera='top',mode='doubles',video=UploadFile(file=f,filename=f'video_{sequence}.mp4'),client_id=client,client_sequence=sequence)

    async def test_replacing_running_video_cancels_it_and_skips_intermediate_upload(self):
        first=await self.upload(1);a=api._jobs[first['id']]
        future=Future();future.set_running_or_notify_cancel();a.update(state='processing',_future=future)
        second=await self.upload(2);b=api._jobs[second['id']]
        self.assertEqual(a['state'],'cancelling');self.assertTrue(a['_cancel_event'].is_set())
        third=await self.upload(3);c=api._jobs[third['id']]
        self.assertEqual(b['state'],'cancelled');self.assertFalse(b['_video_path'].exists())
        self.assertEqual(c['state'],'queued');self.assertTrue(c['_video_path'].exists())
        with self.assertRaises(AnalysisCancelled):api._check_job_cancelled(first['id'])
        await api.cancel_analysis(third['id'])
        self.assertFalse(c['_video_path'].exists())

    async def test_late_upload_response_cannot_replace_newer_selection(self):
        latest=await self.upload(9);old=await self.upload(8)
        self.assertEqual(old['state'],'cancelled')
        self.assertEqual(api._jobs[latest['id']]['state'],'queued')
        self.assertFalse(api._jobs[old['id']]['_video_path'].exists())

    async def test_other_browser_owner_is_preserved_and_queue_position_is_visible(self):
        first=await self.upload(1);api._jobs[first['id']]['state']='processing'
        second=await self.upload(1,client='another-queue-client')
        self.assertFalse(api._jobs[first['id']]['_cancel_event'].is_set())
        result=api.get_analysis(second['id'])
        self.assertEqual(result['queue_position'],1)
        self.assertIn('vị trí 1',result['stage'])
        self.assertEqual(result['progress'],0)

    async def test_queued_future_can_be_cancelled_without_loading_models(self):
        created=await self.upload(1);job=api._jobs[created['id']]
        job['_future']=Future()
        await api.cancel_analysis(created['id'])
        self.assertTrue(job['_future'].cancelled());self.assertFalse(job['_video_path'].exists())
        with patch.object(api,'_run_analysis') as run:
            await api._dispatch_uploaded_analysis(created['id'],job['_video_path'],'top','test.mp4','doubles')
            run.assert_not_called()

    async def test_worker_cancellation_is_a_terminal_state_not_a_failed_model(self):
        created=await self.upload(1);job=api._jobs[created['id']]
        def analyze(*args,check_cancelled,**kwargs):
            with api._jobs_lock:api._cancel_job_locked(job)
            check_cancelled()
        with patch.object(api,'analyze_camera',side_effect=analyze):
            api._run_analysis(created['id'],job['_video_path'],'top','test.mp4','doubles')
        self.assertEqual(job['state'],'cancelled');self.assertFalse(job['_video_path'].exists())


class PipelineCancellationTests(unittest.TestCase):
    def test_cancelling_between_frames_releases_decoder_and_stops_model_calls(self):
        from pickvar.pipeline import analyze_camera
        cfg=load_config();cfg['analyze'].update(reuse_calibration=False,write_preview=False)
        cap=MagicMock();cap.read.return_value=(True,np.zeros((90,160,3),np.uint8));cap.get.return_value=0.
        ball=MagicMock(return_value=[]);ball.recover.return_value=[];ball.note='fixture'
        cancelled=threading.Event()
        def check():
            if cancelled.is_set():raise AnalysisCancelled()
        with patch('pickvar.pipeline.video_info',return_value=dict(fps=30,n_frames=100,width=160,height=90)),patch('pickvar.pipeline.cv2.VideoCapture',return_value=cap),patch('pickvar.pipeline.BallDetector',return_value=ball):
            with self.assertRaises(AnalysisCancelled):
                analyze_camera('/tmp/cancel-test.mp4','top',cfg,use_pose=False,check_cancelled=check,on_frame=lambda *args:cancelled.set())
        self.assertEqual(cap.read.call_count,1);self.assertEqual(ball.call_count,1)
        cap.release.assert_called_once()
