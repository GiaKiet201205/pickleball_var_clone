"""Foot context, uncertain far-floor envelope, and bounded weak ROI evidence."""
import cv2
import numpy as np

from pickvar.ground_contact import ball_hidden_by_person
from pickvar.bounce_v81 import above_visible_floor,floor_veto_margin
from pickvar.court_detection import DetectedCourt
from pickvar.court import COURT_W,COURT_L
from pickvar.bounce_gap_recovery import BounceGapRecovery


def skeleton():
    k=np.zeros((17,3),float)
    for i,xy in {5:(60,50),6:(140,50),7:(50,120),8:(150,120),
                 9:(50,170),10:(150,170),11:(70,180),12:(130,180),
                 15:(60,280),16:(140,280)}.items():k[i]=[*xy,.9]
    return k


def test_reliable_feet_and_torso_replace_loose_bbox():
    box=[0,0,200,400];k=skeleton()
    assert not ball_hidden_by_person([65,279],box,k) # box padding extends far below the actual feet
    assert not ball_hidden_by_person([25,240],box,k) # empty space beside the legs
    assert ball_hidden_by_person([100,100],box,k) # observed torso
    assert ball_hidden_by_person([50,170],box,k) # observed wrist
    k[9]=[65,279,.9]
    assert ball_hidden_by_person([65,279],box,k) # a real low hand contact is still vetoed
    assert ball_hidden_by_person([100,100],box,None) # no pose retains conservative fallback


def test_floor_margin_scales_with_measured_fit_and_remains_capped():
    c=np.float32([[510,290],[770,290],[1180,650],[100,650]])
    h=DetectedCourt(c,.9,{}).projection()
    snapshot=dict(H=h.H.tolist(),orientation='baseline')
    edge=h.court_to_image([[COURT_W/2,COURT_L+3]])[0]
    marginal=[float(edge[0]),float(edge[1]-7)]
    assert above_visible_floor(snapshot,marginal)
    measured=dict(snapshot,image_scale=1.,pixel_uncertainty_px=4.)
    assert floor_veto_margin(measured)==10.
    assert not above_visible_floor(measured,marginal)
    assert above_visible_floor(dict(measured,pixel_uncertainty_px=100.),[edge[0],edge[1]-25])
    assert floor_veto_margin(dict(snapshot,image_scale=1.5))==6.


def frame(y):
    image=np.zeros((120,120,3),np.uint8);image[y-2:y+3,48:53]=(0,230,220)
    return image


class Detector:
    conf=.05
    def __init__(self,score=.8):self.score=score;self.calls=[]
    def _predict(self,crop,imgsz,conf=None):
        self.calls.append((imgsz,conf));self._last_sizes=[(50.,60.,2.)]
        return [(50.,60.,self.score)]


def bounce_gap(detector,anchor_conf=.8,budget=6):
    recovery=BounceGapRecovery(60,extra_per_second=budget)
    def point(f,y,state='det'):
        return dict(f=f,x=50.,y=float(y),state=state,seg=1,conf=anchor_conf,radius_px=2.)
    recovery.observe(0,frame(40),point(0,40),0.,1,detector)
    recovery.observe(1,frame(50),point(1,50),1/60,1,detector)
    recovery.observe(2,frame(60),point(2,60,'pred'),2/60,1,detector)
    result=recovery.observe(3,frame(50),point(3,50),3/60,1,detector)
    return recovery,result


def test_roi_encloses_rebound_tip_even_when_endpoints_coincide():
    detector=Detector();_,found=bounce_gap(detector)
    assert len(found)==1
    assert found[0][0]['f']==2 and found[0][0]['y']==60.
    assert found[0][0]['state']=='det'
    assert len(detector.calls)==1


def test_weak_roi_needs_reliable_anchors_motion_and_compact_pixels():
    detector=Detector(.04);recovery,found=bounce_gap(detector)
    assert len(found)==1 and found[0][0]['conf']==.04
    assert recovery.stats['weak_roi_eligible']==1
    assert detector.calls==[(640,.025)]
    _,found=bounce_gap(Detector(.04),anchor_conf=.07)
    assert not found


def test_added_roi_inference_keeps_per_second_budget():
    detector=Detector();recovery,found=bounce_gap(detector,budget=1)
    assert found
    p=lambda f,y,s:dict(f=f,x=50.,y=float(y),state=s,seg=1,conf=.8,radius_px=2.)
    recovery.observe(4,frame(40),p(4,40,'det'),4/60,1,detector)
    recovery.observe(5,frame(60),p(5,60,'pred'),5/60,1,detector)
    assert recovery.observe(6,frame(50),p(6,50,'det'),6/60,1,detector)==[]
    assert len(detector.calls)==1 and recovery.stats['budget_skipped']>=1
