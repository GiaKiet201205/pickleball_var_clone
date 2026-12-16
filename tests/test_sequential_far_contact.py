"""Sequential VAR regressions; model outputs are synthetic and source-sized."""
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from pickvar.detectors import BallDetector
from pickvar.far_court_search import far_court_roi
from pickvar.tracker import BallTracker
from pickvar.buffered_contact_guard import BufferedContactGuard
from pickvar.contact_context import result_poses

CORNERS = [[100,650],[1180,650],[770,290],[510,290]]
SHAPE = (720,1280,3)
SCENE = [dict(start=0,end=95,scene_id=1)]


def test_far_roi_uses_actual_court_with_apron_and_airspace():
    x,y,x2,y2 = far_court_roi(SHAPE,CORNERS)
    assert x<510<770<x2
    assert y<290<y2<650
    assert 0<=x<x2<=1280 and 0<=y<y2<=720
    assert far_court_roi(SHAPE, [[100,100],[500,100],[500,500],[100,500]]) is None
    assert far_court_roi(SHAPE,None) is None


def test_far_reacquisition_search_remaps_pixels_even_if_global_has_distractor():
    detector=BallDetector.__new__(BallDetector)
    detector.configure_ball_search(dict(ball_tiles=True,buffered_far_roi_imgsz=960))
    detector.imgsz=1280;detector.conf=.05
    roi=far_court_roi(SHAPE,CORNERS)
    calls=[]
    def predict(frame,size):
        calls.append((frame.shape,size))
        if len(calls)==1:
            detector._last_sizes=[(1120.,550.,4.)]
            return [(1120.,550.,.98)] # wrong strong global candidate
        detector._last_sizes=[(20.,30.,2.)]
        return [(20.,30.,.25)]
    detector._predict=predict
    tracker=SimpleNamespace(kf=None,missed=0,last_measurement=None)
    found=detector.buffered_frame(np.zeros(SHAPE,np.uint8),tracker,corners=CORNERS)
    assert len(calls)==2
    x,y,x2,y2=roi
    assert calls[1]==((y2-y,x2-x,3),960)
    assert (x+20.,y+30.,.25) in found
    assert (1120.,550.,.98) in found # ROI is not a hard court filter
    assert detector.radius_at([x+20,y+30])==2.
    assert detector.last_detection_stats['far_roi']


def test_far_tracking_only_accepts_consistent_weak_candidates():
    def make():
        t=BallTracker(acquire_confirm=2,acquire_min_conf=.1,min_candidate_conf=.05,far_acquire=True)
        t.set_frame_size(1280,720);t.set_court_hint(CORNERS)
        return t
    t=make()
    assert t.update(0,[(620.,250.,.08)]) is None
    assert t.update(1,[(622.,250.,.08)]) is None
    assert t.update(2,[(624.,250.,.08)])['state']=='det'
    t=make()
    for f in range(5):
        assert t.update(f,[(620.,250.,.08)]) is None
    t=make()
    for f in range(4):
        assert t.update(f,[(620.+f*2,670.,.08)]) is None
    t=make()
    assert t.update(0,[(620.,250.,.08)]) is None
    assert t.update(1,[]) is None
    assert t.update(2,[(624.,250.,.08)]) is None
    assert t.update(3,[(626.,250.,.08)])['state']=='det'


def test_far_high_confidence_normal_acquisition_unchanged():
    t=BallTracker(acquire_confirm=2,acquire_min_conf=.1,far_acquire=True)
    t.set_frame_size(1280,720);t.set_court_hint(CORNERS)
    assert t.update(0,[(620.,250.,.8)]) is None
    assert t.update(1,[(624.,250.,.8)])['state']=='det'


def pose_result():
    box=np.array([[100,100,200,300]],float)
    k=np.zeros((1,17,3),float)
    for i,p in {7:(145,235),9:(155,260),15:(125,295),16:(175,295)}.items():
        k[0,i]=[*p,.9]
    return SimpleNamespace(boxes=SimpleNamespace(xyxy=box),keypoints=k)


def candidate(xy=(155,250),f=30):
    return dict(type='bounce',frame=f,frame_exact=float(f),ground_frame=float(f),t=f/60,
                ground_contact='estimated',image_xy=list(xy),verdict='IN',
                scene_id=1,verified_boundary=True)


def test_exact_pose_supports_bundled_onnx_and_distinguishes_floor():
    raw=pose_result()
    assert len(result_poses(raw))==1
    boxed=SimpleNamespace(boxes=raw.boxes,keypoints=SimpleNamespace(xy=raw.keypoints[...,:2],conf=raw.keypoints[...,2]))
    assert len(result_poses(boxed))==1
    model=MagicMock();model.predict.return_value=[raw]
    calls=[]
    def reader(frames):
        calls.extend(frames)
        return {f:np.full((32,32,3),f,np.uint8) for f in frames}
    guard=BufferedContactGuard(None,model,60,1280,720,reader=reader)
    # Missing relevant player in the normal sparse tracker must not skip
    # exact-frame validation; only the actual wrist/arm can veto.
    unrelated={30:[dict(bbox=[900,500,1000,650])]}
    assert guard(candidate(),unrelated,[],[],SCENE)=='low_racket_proximity'
    assert int(model.predict.call_args.args[0][0,0,0])==30
    assert guard(candidate((175,295)),{},[],[],SCENE) is None
    assert calls==[28,30,32,28,32] # contact frame reused from cache
    model.predict.reset_mock()
    assert guard(candidate(f=97),{},[],[],SCENE) is None
    model.predict.assert_not_called()


def test_temporal_contact_never_borrows_across_scene_boundary():
    model=MagicMock()
    empty=SimpleNamespace(boxes=None,keypoints=None)
    def predict(im,**kwargs):
        return [empty if int(im[0,0,0])==30 else pose_result()]
    model.predict.side_effect=predict
    reader=lambda fs:{f:np.full((32,32,3),f,np.uint8) for f in fs}
    guard=BufferedContactGuard(None,model,60,1280,720,reader=reader)
    assert guard(candidate(),{},[],[],SCENE)=='temporal_racket_proximity'
    guard.close()
    assert guard(candidate(),{},[],[],[dict(start=30,end=95,scene_id=1)]) is None


def test_sequential_summary_does_not_publish_rejected_racket_contact():
    from backend.app.main import LiveEventSummary
    from pickvar.config import load_config
    cfg=load_config();cfg['analyze']['buffered_verified_calls']=True
    summary=LiveEventSummary()
    guard=MagicMock(return_value='low_racket_proximity')
    with patch('backend.app.main.compute_events',return_value=[candidate()]):
        summary.update([],{},95,60,None,'side',cfg,{},Counter(),
                       analysis_spans=SCENE,contact_guard=guard)
    assert guard.call_count==1
    assert not summary.event_log
    assert summary.bounces==0
    assert summary.bounce_rejections['low_racket_proximity']==1
    assert summary.settled_ground_candidates[0]['proposal_status']=='deferred'


def test_sequential_summary_keeps_valid_floor_when_guard_does_not_veto():
    from backend.app.main import LiveEventSummary
    from pickvar.config import load_config
    cfg=load_config();cfg['analyze']['buffered_verified_calls']=True
    summary=LiveEventSummary()
    with patch('backend.app.main.compute_events',return_value=[candidate((175,295))]):
        summary.update([],{},95,60,None,'side',cfg,{},Counter(),
                       analysis_spans=SCENE,contact_guard=lambda *args:None)
    assert len(summary.event_log)==1
    assert summary.bounces==1
