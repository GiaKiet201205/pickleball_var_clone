"""Batch API withholds hidden hypotheses and publishes binary results only."""
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app import main as api
from pickvar.bounce_v81 import _review_event
from pickvar.occluded_bounce import curved_occluded_turns
from tests.test_hidden_out_recovery import hidden_track


class HiddenOutApi(unittest.TestCase):
    def test_binary_batch_does_not_export_hidden_review_markers(self):
        job_id='hidden-out-regression'
        track,spans,_=hidden_track()
        candidate=curved_occluded_turns(track,spans,60,1.)[0]
        event=_review_event(candidate,spans,60,'retained')
        raw=dict(meta=dict(video='fixture.mp4',width=1280,height=720,fps=60,
                          n_frames_processed=30,calibrated=False,cam='side'),
                 players={},ball=list(track.values()),events=[event],
                 full_court_geometry=dict(rows=[],withheld_count=1),
                 bounce_v81=dict(retained=[event],deferred=[]),court_projections={})
        with api._jobs_lock:api._jobs[job_id]=dict(id=job_id,mode='doubles')
        try:
            with patch.object(api,'analyze_camera',return_value=raw),patch('builtins.print'):
                api._run_analysis(job_id,Path('/tmp/fixture.mp4'),'side','fixture.mp4','doubles')
            job=api._jobs[job_id]
            self.assertEqual(job['state'],'completed',job.get('error'))
            result=job['result']
            self.assertEqual(result['landing_estimates'],[])
            self.assertEqual(result['trajectory_exits'],[])
            self.assertNotIn('occluded_markers',result)
            self.assertEqual(result['summary']['total_bounces'],0)
            self.assertNotIn('occluded_review_count',result['meta'])
        finally:
            with api._jobs_lock:
                api._jobs.pop(job_id,None)
                api._job_frames.pop(job_id,None)


if __name__=='__main__':unittest.main()
