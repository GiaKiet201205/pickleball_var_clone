"""Occluded contacts remain estimated and never create a measured ball sample."""
import unittest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pickvar.occluded_bounce import occluded_gap_turns, public_occluded_markers, partial_occluded_turns
from pickvar.contact_proxy import fitted_support, fitted_bottom
from pickvar.bounce_v81 import analyze_candidates


def fixture():
    fs=[7,8,9,16,17,18]
    track={f:dict(f=f,t=f/30,x=100+2*f,y=100+20*f if f<12.5 else 350-14*(f-12.5),
                  seg=1 if f<=9 else 2,state='det',conf=.8) for f in fs}
    return track,[dict(start=0,end=25,scene_id=1)]


class OccludedBounce(unittest.TestCase):
    def test_measured_legs_bridge_tracker_restart_without_fabricating_samples(self):
        track,spans=fixture();original=dict(track)
        events=occluded_gap_turns(track,spans,30,1.)
        self.assertEqual(len(events),1)
        e=events[0]
        self.assertAlmostEqual(e['frame_exact'],12.5)
        np.testing.assert_allclose(e['image_xy'],[125,350])
        self.assertEqual(e['contact_interval_frames'],[9,16])
        self.assertEqual(e['ground_contact'],'unconfirmed')
        self.assertEqual(track,original)
        self.assertNotIn(e['frame'],track)

    def test_cut_prediction_long_loss_and_smooth_arc_are_not_hidden_contacts(self):
        track,spans=fixture()
        self.assertFalse(occluded_gap_turns(track,[dict(start=0,end=10,scene_id=1),dict(start=11,end=25,scene_id=2)],30,1.))
        track[8]['state']='pred'
        self.assertFalse(occluded_gap_turns(track,spans,30,1.))
        track,spans=fixture();track[12]=dict(track[9],f=12,t=12/30,conf=.01)
        self.assertFalse(occluded_gap_turns(track,spans,30,1.,weak_floor=.05))
        track,spans=fixture()
        for f in track:track[f]['y']=400-1000*(track[f]['t']-12.5/30)**2
        self.assertFalse(occluded_gap_turns(track,spans,30,1.))
        track,spans=fixture()
        for f in (16,17,18):track[f]['t']+=1
        self.assertFalse(occluded_gap_turns(track,spans,30,1.))

    def test_fitted_box_proxy_uses_visible_brackets_and_extra_uncertainty(self):
        track,spans=fixture();e=occluded_gap_turns(track,spans,30,1.)[0]
        e.update(proposal_status='retained',original_ground_evidence='measured_flight_break')
        fit=fitted_support(e,track,spans,30,1.)
        self.assertIsNotNone(fit)
        cache={}
        for f in (9,16):
            p=track[f];cache[f]=[dict(box=[p['x']-2,p['y']-2,p['x']+2,p['y']+2],center=[p['x'],p['y']],clipped=False,conf=.8,origin='full')]
        proxy=fitted_bottom(e,fit,track,cache,1.)
        self.assertEqual(proxy['status'],'fitted_proxy')
        np.testing.assert_allclose(proxy['contact_image_xy'],[125,352])
        self.assertGreater(proxy['extra_margin_px'],e['measured_fit']['occlusion_margin_px'])
        self.assertIsNone(fitted_bottom(e,fit,track,{9:cache[9]},1.))

    def test_review_markers_never_upgrade_ambiguous_hand_contact_to_binary_call(self):
        track,spans=fixture();e=occluded_gap_turns(track,spans,30,1.)[0]
        e.update(proposal_status='deferred',occlusion_review=True,review_reason='occluded_hand_or_paddle')
        markers=public_occluded_markers(dict(deferred=[e]))
        self.assertEqual(markers[0]['verdict'],'REVIEW')
        self.assertEqual(markers[0]['ground_contact'],'unconfirmed')
        self.assertNotIn('decision_code',markers[0])
        self.assertFalse(public_occluded_markers(dict(deferred=[dict(e,review_reason='near_observed_hit')])))
        self.assertFalse(public_occluded_markers(dict(retained=[e]),[dict(e,verdict='IN')]))

    def test_supplied_partially_visible_contact_produces_review_hypothesis(self):
        sample=json.loads((Path(__file__).parent/'fixtures'/'partial_occluded_turn.json').read_text())
        track={p['f']:p for p in sample['points']}
        events=partial_occluded_turns(track,[dict(start=750,end=775,scene_id=1)],sample['fps'],1.,weak_floor=.05)
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['frame'],sample['expected_frame'])
        self.assertEqual(events[0]['source'],'occluded_partial_floor')
        self.assertTrue(events[0]['occluded_partial'])
        self.assertGreaterEqual(len(events[0]['evidence_frames']),7)
        marker=public_occluded_markers(dict(retained=events))[0]
        self.assertEqual(marker['verdict'],'REVIEW')
        self.assertEqual(marker['ground_contact'],'unconfirmed')

    def analyze(self, *, hand=False, hit=False):
        track,spans=fixture()
        def tensor(array):return SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:array))
        box=np.array([[80,150,180,600 if hand else 370]],float)
        k=np.zeros((1,17,2));conf=np.zeros((1,17))
        if hand:
            for i,xy in {7:(120,330),9:(125,350),8:(120,330),10:(125,350),15:(120,590),16:(160,590)}.items():
                k[0,i]=xy;conf[0,i]=.9
        pose=SimpleNamespace(predict=lambda *a,**kw:[SimpleNamespace(boxes=SimpleNamespace(xyxy=tensor(box)),
                            keypoints=SimpleNamespace(xy=tensor(k),conf=tensor(conf)))])
        class Capture:
            def isOpened(self):return True
            def read(self):return True,np.zeros((720,1280,3),np.uint8)
            def release(self):pass
        events=[dict(type='hit',frame=12,frame_exact=12.5,t=12.5/30,image_xy=[125,350],source='paddle')] if hit else []
        with patch('pickvar.bounce_v81.cv2.VideoCapture',return_value=Capture()):
            return analyze_candidates('fixture',events,list(track.values()),{},spans,{},30,1280,720,pose,
                                      gap_experimental=True,occluded_gap_experimental=True)

    def test_batch_engine_retains_floor_fit_and_defers_hand_ambiguity(self):
        normal=self.analyze()
        self.assertEqual(len(normal['retained']),1)
        self.assertTrue(normal['retained'][0]['occluded'])
        self.assertEqual(normal['gap_audit']['occluded_added_frames'],[12])
        ambiguous=self.analyze(hand=True)
        self.assertFalse(ambiguous['retained'])
        self.assertEqual(ambiguous['deferred'][0]['review_reason'],'occluded_hand_or_paddle')
        self.assertEqual(len(public_occluded_markers(ambiguous)),1)
        hit=self.analyze(hand=True,hit=True)
        self.assertFalse(public_occluded_markers(hit))


if __name__=='__main__':unittest.main()
