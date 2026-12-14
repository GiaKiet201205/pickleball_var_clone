from unittest.mock import Mock

import numpy as np

from pickvar.ball_patch import load_prior
from pickvar.bounce_v81 import stroke_reversal
from pickvar.detectors import BallDetector
from pickvar.tracker import BallTracker


def test_far_search_maps_boxes_despite_unrelated_strong_point():
    frame = np.zeros((720,1280,3),np.uint8)
    snap = dict(corner_scope='full', corners=[[440,180],[840,180],[1200,690],[80,690]])
    detector = BallDetector.__new__(BallDetector)
    detector._frame_sizes = []
    detector._last_sizes = [(50,100,3)]
    detector._predict = Mock(return_value=[(50,100,.2)])
    tracker = BallTracker()
    strong = [(1100,600,.9)]
    points = detector.court_search(frame,tracker,strong,snap)
    assert points == [(400.,161.,.2)]
    assert detector.radius_at(points[0]) == 3
    assert not detector.court_search(frame,tracker,strong,dict(snap,corner_scope='near'))
    tracker.update(1,strong)
    assert not detector.court_search(frame,tracker,strong,snap)
    tracker.update(2,[])
    assert detector.court_search(frame,tracker,[],snap) == [(818.,474.,.2)]


def test_patch_needs_motion_and_an_anchor():
    score = load_prior()
    assert score(np.zeros((720,1280,3),np.uint8),30,40)<0
    tracker = BallTracker(acquire_confirm=2,acquire_min_conf=.1,min_candidate_conf=.05)
    for f in range(2):
        tracker.weak_starts = {(40+5*f,60)}
        assert tracker.update(f,[(40+5*f,60,.07)]) is None
    point = tracker.update(2,[(50,60,.13)])
    assert point['conf']==.13 and point['state']=='det'


def test_reversal_needs_arm_and_same_segment():
    k = np.zeros((17,2))
    k[[7,9,15,16]] = [[120,210],[150,230],[125,295],[175,295]]
    pose = ([100,100,200,300],k,np.ones(17))
    event = dict(frame=10,image_xy=[198,250])
    track = {i:dict(x=198-9*abs(i-10),y=250-4*abs(i-10),state='det',seg=1)
             for i in range(7,14)}
    assert stroke_reversal(event,[pose],track,1,30)
    assert not stroke_reversal(event,[],track,1,30)
    track[13]['seg']=2
    assert not stroke_reversal(event,[pose],track,1,30)
    track[13].update(seg=1,x=225)
    assert not stroke_reversal(event,[pose],track,1,30)


def test_highlight_needs_motion_and_does_not_follow_feet_or_cross_scenes():
    import cv2
    from pickvar.lime_search import LimeSearch
    def frame(x):
        a = np.zeros((720,1280,3),np.uint8)
        cv2.circle(a,(x,200),4,(140,240,195),-1)
        return a
    search = LimeSearch()
    assert search.update(frame(440),0,0) is None
    assert search.update(frame(450),1,0) is None
    assert np.allclose(search.update(frame(460),2,0),[460,200])
    assert search.update(frame(470),3,0,[{'bbox':[440,100,490,205]}]) is None
    assert search.update(frame(480),4,1) is None
    assert search.update(frame(490),8,1) is None
    assert search.update(frame(490),9,1) is None


def test_highlight_roi_requires_matching_yolo_and_keeps_original_confidence():
    detector = BallDetector.__new__(BallDetector)
    detector._frame_sizes = []
    detector._last_sizes = [(96,96,3)]
    detector._predict = Mock(side_effect=[[],[(15,70,.95)],[(96,96,.09)]])
    frame = np.zeros((720,1280,3),np.uint8)
    for _ in range(2):
        assert detector.highlight_search(frame,(810,240),[]) == []
    assert detector.highlight_search(frame,(810,240),[]) == [(810,240,.09)]
    assert detector.radius_at([810,240]) == 3
    assert detector.highlight_search(frame,(810,240),[(811,239,.4)]) == []
    assert detector._predict.call_count == 3


def test_fast_subframe_impact_requires_both_real_boxes(monkeypatch):
    from pickvar.rally_bounce import measured_floor_proposals
    from pickvar.bounce_v81 import _review_event
    from pickvar import contact_proxy
    # A fast incoming ball moves more than ten pixels in a fraction of a frame.
    xy = [(840,279),(862,309),(884,342),(908,378),(933,420),
          (959,465),(985,480),(1014,481),(1043,484),(1076,489)]
    track = {f:dict(f=f,t=f/29.97,x=x,y=y,state='det',seg=1,conf=.3,
        crop_box=dict(center=[x,y],box=[x-7,y-7,x+7,y+7],conf=.3,
                      origin='roi',clipped=False)) for f,(x,y) in enumerate(xy)}
    spans = [dict(start=0,end=9,scene_id=0)]
    proposals = measured_floor_proposals(track,spans,29.97,1)
    assert len(proposals)==1
    e = _review_event(proposals[0],spans,29.97,'retained')
    assert e['measured_fit']['subframe_proxy'] and 5.2<e['frame_exact']<5.5
    cap = Mock()
    cap.read.return_value = (True,np.zeros((720,1280,3),np.uint8))
    monkeypatch.setattr(contact_proxy.cv2,'VideoCapture',lambda _:cap)
    monkeypatch.setattr(contact_proxy,'boxes_at',lambda *_:[])
    def run():
        return contact_proxy.estimate_contacts('video',[e],list(track.values()),None,
            1280,720,fps=29.97,spans=spans,recover_fitted=True)['rows'][0]
    row = run()
    assert row['status']=='fitted_proxy' and row['bracket_frames']==[5,6]
    assert np.allclose(row['contact_image_xy'],[968,490],atol=3)
    track[6]['crop_box']['clipped']=True
    assert run()['contact_image_xy'] is None
