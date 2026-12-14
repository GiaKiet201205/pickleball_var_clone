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
