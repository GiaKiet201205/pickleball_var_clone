"""Hidden contacts stay hypotheses; short exits need measured OUT geometry."""
import copy
import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from pickvar.bounce_evaluation import evaluate, read_labels, result_predictions
from pickvar.bounce_v81 import _review_event
from pickvar.contact_proxy import fitted_support
from pickvar.court import COURT_W, COURT_L
from pickvar.curved_bounce import curved_bounce_candidates
from pickvar.occluded_bounce import curved_occluded_turns, public_occluded_markers
from pickvar.paint_geometry import public_landing_estimates
from pickvar.rally_bounce import measured_floor_proposals, outward_approach, short_exit_candidates


def hidden_track(fps=60, missing=8, smooth=False):
    left, right = 12, 13 + missing
    exact = (left + right) / 2
    fs = list(range(left-3,left+1))+list(range(right,right+4))
    track = {}
    for f in fs:
        t = (f-exact)*60/fps
        track[f] = dict(f=f,t=f/fps,x=300+2*t,y=350+10*t+.2*t*t-(0 if smooth else 18*max(t,0)),
                        seg=int(f>exact),state='det',conf=.8)
    return track,[dict(start=0,end=60,scene_id=1)],exact


def short_track():
    fs = [7,8,9,10,13,14]
    return [dict(f=f,t=f/60,x=180-4*f,y=100+10*f if f<11.5 else 215-7*(f-11.5),
                 state='det',conf=.8,seg=1,scene=1) for f in fs]


class HiddenOutRecovery(unittest.TestCase):
    def test_long_hidden_fit_at_30_and_60fps(self):
        for fps in (30,60):
            for missing in (2,4,6,8):
                track,spans,exact=hidden_track(fps,missing)
                original=copy.deepcopy(track)
                events=curved_occluded_turns(track,spans,fps,1.)
                self.assertEqual(len(events),1,(fps,missing))
                e=events[0]
                self.assertAlmostEqual(e['frame_exact'],exact,places=3)
                self.assertTrue(e['marker_only'])
                self.assertEqual(e['ground_contact'],'unconfirmed')
                self.assertNotIn(e['frame'],track)
                self.assertEqual(track,original)
                reviewed=_review_event(e,spans,fps,'retained')
                self.assertTrue(reviewed['marker_only'])
                self.assertIsNone(fitted_support(reviewed,track,spans,fps,1.))
                marker=public_occluded_markers(dict(retained=[reviewed]))[0]
                self.assertEqual(marker['verdict'],'REVIEW')
                self.assertNotIn('decision_code',marker)

    def test_long_fit_rejects_arc_cut_epoch_bad_leg_and_weak_anchor(self):
        track,spans,_=hidden_track(smooth=True)
        self.assertFalse(curved_occluded_turns(track,spans,60,1.))
        for field,value in [('scene',2),('geometry_epoch',2),('seg',99),('conf',.01)]:
            track,spans,_=hidden_track()
            track[10][field]=value
            self.assertFalse(curved_occluded_turns(track,spans,60,1.),field)
        track,spans,_=hidden_track()
        self.assertFalse(curved_occluded_turns(track,[dict(start=0,end=15,scene_id=1),dict(start=16,end=60,scene_id=2)],60,1.))
        # An existing low-confidence measurement is still a measurement.
        track[16]=dict(track[12],f=16,t=16/60,conf=.01)
        self.assertFalse(curved_occluded_turns(track,spans,60,1.))

    def test_extended_limits_are_opt_in(self):
        track,_,_=hidden_track(30,8)
        pts=[dict(p,scene=1,seg=1) for p in track.values()]
        self.assertFalse(curved_bounce_candidates(pts,30,max_missing=10))
        self.assertTrue(curved_bounce_candidates(pts,30,max_missing=10,max_gap_s=.36,max_span_s=.75))
        with self.assertRaises(ValueError):curved_bounce_candidates(pts,30,max_gap_s=float('nan'))

    def test_short_exit_fit_requires_real_bracket_and_four_strong_incoming(self):
        points=short_track()
        events=short_exit_candidates(points,60,1.)
        self.assertEqual(len(events),1)
        self.assertAlmostEqual(events[0]['frame_exact'],11.5)
        self.assertTrue(events[0]['short_exit_estimate'])
        points[-1]['seg']=2
        self.assertFalse(short_exit_candidates(points,60,1.))
        points=short_track()
        for p in points:p['y']=100+10*p['f']+.1*p['f']**2
        self.assertFalse(short_exit_candidates(points,60,1.))

    def test_outward_context_is_local_and_directional(self):
        outline=np.float32([[100,100],[300,100],[300,400],[100,400]])
        def leg(xs):return [dict(f=i,t=i/60,x=x,y=250) for i,x in enumerate(xs)]
        self.assertTrue(outward_approach(leg([95,85,75]),outline,60,1.))
        self.assertFalse(outward_approach(leg([75,85,95]),outline,60,1.))
        self.assertFalse(outward_approach(leg([-200,-210,-220]),outline,60,1.))
        self.assertFalse(outward_approach(leg([75,75,75]),outline,60,1.))

    def test_short_exit_needs_primary_court_and_proxy_support(self):
        points=short_track();track={p['f']:p for p in points};spans=[dict(start=0,end=20,scene_id=1)]
        self.assertFalse(measured_floor_proposals(track,spans,60,1.))
        seed=np.float32([[100,100],[300,100],[300,400],[100,400]])
        world=np.float32([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
        snapshots={0:dict(H=cv2.getPerspectiveTransform(seed,world).tolist())}
        events=measured_floor_proposals(track,spans,60,1.,snapshots=snapshots)
        self.assertEqual(len(events),1)
        e=_review_event(events[0],spans,60,'retained')
        self.assertEqual(e['source'],'short_exit_floor')
        self.assertIsNotNone(fitted_support(e,track,spans,60,1.))
        e['measured_fit']['support_frames']=e['evidence_frames'][1:]
        self.assertIsNone(fitted_support(e,track,spans,60,1.))

    def test_short_exit_publisher_never_upgrades_to_in_or_confirmed(self):
        e=dict(type='bounce',frame=12,frame_exact=11.5,t=11.5/60,image_xy=[134,215],
               source='short_exit_floor',scene_id=1,proposal_status='retained',
               short_exit_estimate=True,court_context_verified=True,ground_contact='unconfirmed')
        def geometry(status,code):return dict(rows=[dict(frame=12,source=e['source'],
            geometry=dict(geometric_status=status),sensitivity={'3':status,'5':status,'8':status},
            diagnostic_binary_code=code,contact=[134,217],contact_method='bracketed_bbox_fitted_bottom')])
        self.assertFalse(public_landing_estimates([e],geometry('IN',1)))
        out=public_landing_estimates([e],geometry('OUT',2))
        self.assertEqual(out[0]['result_kind'],'trajectory_landing_estimate')
        self.assertEqual(out[0]['ground_contact'],'unconfirmed')
        self.assertFalse(public_landing_estimates([dict(e,court_context_verified=False)],geometry('OUT',2)))
        self.assertFalse(public_landing_estimates([dict(e,marker_only=True)],geometry('OUT',2)))

    def test_labels_keep_legacy_csv_and_validate_calls(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'labels.csv'
            path.write_text('video,frame,type,x,y\na,12,bounce,3,4\n')
            self.assertEqual(read_labels(path)[0]['call'],'')
            path.write_text('video,frame,type,x,y,call\na,12,bounce_occluded,3,4,OUT\n')
            self.assertEqual(read_labels(path)[0]['call'],'OUT')
            for kind,call in [('hit','OUT'),('bounce','MAYBE')]:
                path.write_text(f'video,frame,type,x,y,call\na,12,{kind},3,4,{call}\n')
                with self.assertRaises(ValueError):read_labels(path)

    def test_timing_visibility_and_call_scores_do_not_hide_abstentions(self):
        labels=[dict(video='a',frame=f,type=k,call=c) for f,k,c in
                [(10,'bounce','IN'),(20,'bounce_occluded','OUT'),(30,'bounce','OUT'),(40,'bounce','IN')]]
        pred=[dict(video='a',frame=f,verdict=c) for f,c in [(11,'IN'),(20,'REVIEW'),(31,'IN')]]
        pred.append(dict(video='a',frame=40,type='trajectory_exit',verdict='OUT'))
        report=evaluate(labels,pred)
        self.assertEqual((report['tp'],report['fp'],report['fn']),(3,0,1))
        self.assertEqual(report['by_visibility']['bounce_occluded']['recall'],1.)
        self.assertEqual(report['line_calls']['correct'],1)
        self.assertEqual(report['line_calls']['wrong'],1)
        self.assertEqual(report['line_calls']['abstained'],1)
        self.assertEqual(report['line_calls']['missed'],1)
        self.assertEqual(report['line_calls']['end_to_end_recall'],.25)
        self.assertEqual(report['ignored_trajectory_exits'],1)

    def test_result_extraction_separates_opt_in_reviews_and_last_seen(self):
        r=dict(meta=dict(video='a'),events=[dict(frame=5,type='hit')],landing_estimates=[dict(frame=12,type='bounce',verdict='OUT')],
               occluded_markers=[dict(frame=20,type='bounce',verdict='REVIEW')],
               trajectory_exits=[dict(frame=25,type='trajectory_exit',verdict='OUT')])
        self.assertEqual(len(result_predictions(r)[1]),1)
        self.assertEqual(len(result_predictions(r,include_review=True)[1]),2)


if __name__=='__main__':unittest.main()
