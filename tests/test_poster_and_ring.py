import cv2
import numpy as np
from pickvar.ball_pixels import BufferedMotionHistory,ball_pixel_measurement,ring_fields
from pickvar.bounce_v81 import above_visible_floor
from pickvar.court import COURT_W,COURT_L,CourtHomography
from pickvar.near_court import apply_near_half_calls
from pickvar.config import load_config
from pickvar.frame_clock import FileFrameClock
from pickvar.tracker import BallTracker


def snapshot():
    image=np.float32([[100,650],[1180,650],[770,290],[510,290]])
    world=np.float32([[0,0],[COURT_W,0],[COURT_W,COURT_L],[0,COURT_L]])
    H=cv2.getPerspectiveTransform(image,world)
    return dict(H=H.tolist(),orientation='baseline',view='side',scope='full',
                source='automatic_white_lines',uncertainty_m=.04)


def test_reject_poster_not_real_far_out():
    snap=snapshot()
    h=CourtHomography(snap['H'])
    far_out=h.court_to_image([[COURT_W/2,COURT_L+1.]])[0]
    assert not above_visible_floor(snap,far_out)
    assert above_visible_floor(snap,[640,200])
    assert not above_visible_floor(dict(snap,orientation='side_on'),[640,200])
    cfg=load_config()
    cfg['analyze']['buffered_verified_calls']=True
    e=dict(type='bounce',frame=30,frame_exact=30.,t=1.,image_xy=[640,200],
           ground_contact='confirmed',ground_evidence='shadow_convergence',verdict='OUT')
    blocked=apply_near_half_calls([e],{}, {30:snap},30,cfg,automatic=True)[0]
    assert blocked['ground_contact']=='rejected'
    assert blocked['review_reason']=='above_floor_limit'
    assert 'verdict' not in blocked


def test_near_and_far_measured_rings_fit_source_pixels():
    image=np.zeros((150,230,3),np.uint8)
    cv2.circle(image,(70,70),8,(0,240,220),-1)
    cv2.circle(image,(170,80),2,(0,240,220),-1)
    near=ball_pixel_measurement(image,(66,70),5.)
    far=ball_pixel_measurement(image,(169,80),2.)
    assert near is not None and abs(near[0]-70)<.5 and 7.5<=near[2]<=9
    assert far is not None and abs(far[0]-170)<.5 and 2<=far[2]<=3
    assert ball_pixel_measurement(image,(110,80),3.) is None
    p=dict(state='det',x=66,y=70,radius_px=5.,display_xy=list(near[:2]),display_radius_px=near[2])
    assert ring_fields(p)['ball_ring']==[70.,70.]
    assert ring_fields(dict(p,state='pred'))['ball_ring'] is None


def test_temporal_pixels_reject_static_poster_but_keep_ball_over_it():
    background=np.zeros((100,100,3),np.uint8)
    cv2.circle(background,(50,50),5,(0,240,220),-1)
    history=BufferedMotionHistory()
    history.observe(background.copy());history.observe(background.copy())
    assert history.changed(background,(50,50)) is False
    ball=background.copy();cv2.circle(ball,(53,50),2,(255,255,255),-1)
    assert history.changed(ball,(53,50)) is True


def test_far_weak_track_survives_unrelated_pending_candidate_and_miss():
    t=BallTracker(acquire_confirm=2,acquire_min_conf=.1,min_candidate_conf=.05,far_acquire=True)
    t.set_frame_size(1280,720);t.set_court_hint([[100,650],[1180,650],[770,290],[510,290]])
    assert t.update(0,[(620.,250.,.06),(1120.,650.,.9)]) is None
    assert t.update(1,[]) is None
    assert t.update(2,[(624.,250.,.06)]) is None
    assert t.update(3,[(626.,250.,.06)])['state']=='det'


def test_source_clock_does_not_accumulate_duplicate_pts_drift():
    clock=FileFrameClock(60)
    pts=[.1,.1166667,.1166667,.1333333,.1500000]
    values=[clock.time(f,p) for f,p in enumerate(pts)]
    assert all(b>a for a,b in zip(values,values[1:]))
    assert abs(values[-1]-.05)<1e-6
    c=FileFrameClock(60)
    assert [c.time(i,0.) for i in range(3)]==[0.,1/60,2/60]


def test_gap_pixel_ring_uses_visible_ball_but_never_exports_bounce_evidence():
    from pickvar.bounce_gap_recovery import BounceGapRecovery
    class Empty:
        conf=.05
        def _predict(self,*args,**kwargs):
            self._last_sizes=[]
            return []
    rec=BounceGapRecovery(60)
    detector=Empty()
    for f,state in enumerate(['det','det','pred','det']):
        image=np.zeros((180,240,3),np.uint8)
        x=70+5*f
        cv2.circle(image,(x,90),2,(0,240,220),-1)
        p=dict(f=f,x=float(x),y=90.,state=state,seg=1,radius_px=2.,
               display_xy=[float(x),90.],display_radius_px=2.5)
        assert rec.observe(f,image,p,f/60,0,detector)==[]
    assert len(rec.display_pixels)==1
    gap=rec.display_pixels[0]
    assert gap['f']==2 and gap['xy']==[80.,90.]
    assert ring_fields(dict(state='interp',seg=1,x=80.,y=90.),gap)['ball_ring_source']=='verified_pixels'
    assert ring_fields(dict(state='interp',seg=2,x=80.,y=90.),gap)['ball_ring'] is None
