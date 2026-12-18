"""Measured gap intersections, half volleys and final publication regressions."""
from copy import deepcopy
from collections import Counter
from unittest.mock import patch
from pathlib import Path
import json

import pytest

from pickvar.short_gap_contact import fit_short_gap,short_gap_landings
from pickvar.automatic_calls import fitted_side_landings
from pickvar.buffered_floor_evidence import ground_publication_evidence,check_buffered_call
from pickvar.buffered_landings import reconcile_buffered_landings,final_verified_candidates


def track(missing=(30,31),contact=30.5,vin=(2.,5.),vout=(2.,-3.)):
    return [dict(f=f,t=f/60,x=100+(f-contact)*(vin[0] if f<contact else vout[0]),
                 y=300+(f-contact)*(vin[1] if f<contact else vout[1]),
                 state='det',seg=1,conf=.8,radius_px=3.)
            for f in range(20,43) if f not in missing]


def candidate(ball):
    events=short_gap_landings(ball,60)
    assert len(events)==1
    return dict(events[0],verdict='IN',verified_boundary=True,court_xy=[3.,4.],scene_id=1)


@pytest.mark.parametrize('missing,contact',[((30,),30.),((30,31),30.5),((30,31,32),31.)])
def test_one_to_three_missing_frames_are_localized_without_making_detections(missing,contact):
    ball=track(missing,contact);saved=deepcopy(ball)
    fit=fit_short_gap(ball,contact,60)
    assert fit is not None
    assert abs(fit['contact_frame']-contact)<1e-6
    assert fit['missing_frames']==len(missing)
    assert max(abs(a-b) for a,b in zip(fit['center_image_xy'],[100,300]))<1e-6
    assert ball==saved
    assert all(p['f'] not in missing and p['state']=='det' for p in ball)
    e=candidate(ball)
    assert e['ground_contact']=='estimated' and e['unmeasured_contact']
    assert check_buffered_call(e,ball,{},60,1.,{},lambda *a:None,[],[])==('bounded_gap_rebound',None)


def test_large_gap_track_switch_timing_error_or_predicted_legs_are_rejected():
    assert fit_short_gap(track(missing=(),contact=30.),30.,60) is None
    assert fit_short_gap(track((30,31,32,33),31.5),31.5,60) is None
    for defect in ['segment','scene','time','predicted','unmeasured_prefix','lateral']:
        ball=track()
        for p in ball:
            if defect=='scene':p['scene_id']=1 if p['f']<32 else 2
            if p['f']>=32:
                if defect=='segment':p['seg']=2
                if defect=='time':p['t']+=.2
                if defect=='predicted':p['state']='interp'
                if defect=='unmeasured_prefix':p['display_recovered']=True
                if defect=='lateral':p['x']+=40
        assert fit_short_gap(ball,30.5,60) is None,defect


def test_smooth_apex_stationary_ball_and_powered_stroke_are_not_gap_bounces():
    for mode in ['smooth','stationary','powered']:
        ball=track(vout=(2,-15)) if mode=='powered' else track()
        for p in ball:
            if mode=='smooth':p['y']=300-.3*(p['f']-30.5)**2
            if mode=='stationary':p['x'],p['y']=100,300
        assert fit_short_gap(ball,30.5,60) is None,mode


def test_gap_outside_and_near_racket_still_require_floor_context_and_pose():
    ball=track();e=candidate(ball)
    assert check_buffered_call(e,ball,{},60,1.,{},None,[],[])[1]=='ground_pose_unavailable'
    assert check_buffered_call(e,ball,{},60,1.,{},lambda *a:'low_racket_proximity',[],[])[1]=='low_racket_proximity'
    assert ground_publication_evidence(dict(e,court_xy=[3.,15.]),ball,{},60)[1]=='far_out_requires_shadow'
    assert ground_publication_evidence(dict(e,court_xy=[-3.,4.]),ball,{},60)[1]=='gap_floor_context_unknown'
    side_out=dict(e,verdict='OUT',court_xy=[-.5,4.])
    assert ground_publication_evidence(side_out,ball,{},60)[0]=='bounded_gap_rebound'


def test_valid_half_volley_bounce_survives_later_hit_but_exact_hit_does_not():
    ball=track(missing=(),contact=30.)
    hit=dict(type='hit',source='measured_paddle',frame=36,frame_exact=36.,t=.6,image_xy=[100,300])
    # A stroke six frames later must not suppress the measured earlier bounce.
    proposed=fitted_side_landings(ball,[hit],{},60,perspective_recovery=True)
    assert any(abs(e['frame_exact']-30)<1 for e in proposed)
    exact=dict(hit,frame=30,frame_exact=30.,t=.5)
    proposed=fitted_side_landings(ball,[exact],{},60,perspective_recovery=True)
    assert not any(abs(e['frame_exact']-30)<1 for e in proposed)


def test_gap_proof_is_preserved_in_final_reconciliation_without_paint_fabrication():
    ball=track();e=dict(candidate(ball),event_status='settled',ground_publication_evidence='bounded_gap_rebound')
    assert final_verified_candidates([e],[],60)[0][0]['unmeasured_contact']
    calls,_=reconcile_buffered_landings([e],[],60,require_ground_proof=True)
    assert len(calls)==1 and calls[0]['verdict']=='IN'
    unproved=dict(e);unproved.pop('ground_publication_evidence')
    assert not reconcile_buffered_landings([unproved],[],60,require_ground_proof=True)[0]


def test_real_summary_publishes_estimated_gap_and_blocks_exact_pose_veto():
    from backend.app.main import LiveEventSummary
    from pickvar.config import load_config
    cfg=load_config();cfg['analyze'].update(buffered_verified_calls=True,buffered_strict_floor=True)
    ball=track();e=candidate(ball)
    for reason,expected in [(None,1),('low_racket_proximity',0)]:
        summary=LiveEventSummary()
        with patch('backend.app.main.compute_events',return_value=[e]), \
             patch('backend.app.main.fitted_side_landings',return_value=[]):
            summary.update(ball,{},100,60,None,'side',cfg,{},Counter(),contact_guard=lambda *a:reason)
        assert len(summary.event_log)==expected
        if expected:assert summary.event_log[0]['ground_publication_evidence']=='bounded_gap_rebound'


@pytest.mark.parametrize('missing',[(3754,),(3753,3754),(3753,3754,3755)])
def test_masked_real_measurements_keep_contact_inside_bracket(missing):
    # Deliberately remove observations from a verified real rebound. This
    # tests tolerance to gaps, not recall on naturally missing real frames.
    data=json.loads((Path(__file__).parent/'fixtures/1588_measured_rebound.json').read_text())
    ball=[p for p in data['ball'] if p['f'] not in missing]
    fit=fit_short_gap(ball,3754,data['fps'],1.5)
    assert fit is not None
    assert abs(fit['contact_frame']-data['contact_frame'])<.15
    assert max(abs(x-y) for x,y in zip(fit['center_image_xy'],data['center']))<1.
    assert fit['bracket_frames'][0]<fit['contact_frame']<fit['bracket_frames'][1]
    assert set(fit['support_frames']).isdisjoint(missing)
