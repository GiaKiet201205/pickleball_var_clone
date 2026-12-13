import unittest
from copy import deepcopy
from pickvar.display_track import recover_display_track


class DisplayTrackTests(unittest.TestCase):
    def test_cached_neural_path_is_recovered_without_changing_event_evidence(self):
        ball=[dict(f=f,t=f/60,x=100+4*f,y=200.,conf=.8,state='det',seg=1) for f in (3,4,5)]
        original=deepcopy(ball)
        raw={f:[(100+4*f,200.,.8)] for f in range(9)}
        output=recover_display_track(ball,raw,[dict(start=0,end=8,scene_id=1)],{},60,1280,9)
        self.assertEqual([p['f'] for p in output],list(range(9)))
        self.assertEqual(ball,original)
        self.assertTrue(next(p for p in output if p['f']==2)['display_recovered'])
        self.assertEqual([p for p in output if p['f'] in (3,4,5)],ball)

    def test_scene_changes_and_ambiguous_measurements_stop_recovery(self):
        ball=[dict(f=f,t=f/60,x=100+4*f,y=200.,conf=.8,state='det',seg=1) for f in (3,4,5)]
        spans=[dict(start=0,end=2,scene_id=0),dict(start=3,end=8,scene_id=1)]
        raw={f:[(100+4*f,200.,.8)] for f in range(9)}
        output=recover_display_track(ball,raw,spans,{},60,1280,9)
        self.assertFalse(any(p['f']<3 for p in output))
        raw[6].append((124.,202.,.8))
        output=recover_display_track(ball,raw,spans,{},60,1280,9)
        self.assertFalse(any(p['f']>5 for p in output))

    def test_missing_detections_do_not_become_forecasts(self):
        ball=[dict(f=f,t=f/60,x=100+4*f,y=200.,conf=.8,state='det',seg=1) for f in (3,4,5)]
        output=recover_display_track(ball,{f:[] for f in range(9)},[dict(start=0,end=8)],{},60,1280,9)
        self.assertEqual(output,ball)
