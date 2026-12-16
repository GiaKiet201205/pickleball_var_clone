import numpy as np
from pickvar.bounce_gap_recovery import BounceGapRecovery


class Detector:
    conf=.05
    def _predict(self, crop, imgsz, conf=None):
        # Coordinates in the original crop (left/top clipped to zero).
        self._last_sizes=[(50.,58.,2.)]
        return [(50.,58.,.8)]


def test_gap_recovery_requires_same_segment_and_actual_detector():
    def image(y):
        frame=np.zeros((120,120,3),dtype=np.uint8)
        frame[y-2:y+3,48:53]=(0,230,220)
        return frame
    rec=BounceGapRecovery(30)
    detector=Detector()
    def p(f,y,state='det',seg=1):
        return dict(f=f,x=50.,y=y,state=state,seg=seg,radius_px=2.)
    assert rec.observe(0,image(45),p(0,45),0,0,detector)==[]
    assert rec.observe(1,image(52),p(1,52),1/30,0,detector)==[]
    assert rec.observe(2,image(59),p(2,59,'pred'),2/30,0,detector)==[]
    recovered=rec.observe(3,image(64),p(3,64),3/30,0,detector)
    assert len(recovered)==1 and recovered[0][0]['f']==2
    assert recovered[0][0]['state']=='det'
    assert recovered[0][0]['recovery']=='buffered_roi'
    rec.observe(4,image(70),p(4,70,'pred'),4/30,0,detector)
    assert rec.observe(5,image(75),p(5,75,seg=2),5/30,0,detector)==[]
    rec.observe(6,image(78),p(6,78,'pred',seg=2),6/30,0,detector)
    assert rec.observe(7,image(80),p(7,80,seg=2),7/30,1,detector)==[]


def test_gap_recovery_does_not_invent_detection():
    class Empty(Detector):
        def _predict(self,*args,**kwargs):
            self._last_sizes=[]
            return []
    rec=BounceGapRecovery(30)
    frame=np.zeros((120,120,3),dtype=np.uint8)
    for f,state in enumerate(['det','det','pred','det']):
        result=rec.observe(f,frame,dict(f=f,x=50.,y=45.+f*7,state=state,seg=1),f/30,0,Empty())
        assert result==[]


def test_gap_model_candidate_on_unchanged_poster_is_not_ground_evidence():
    frame=np.zeros((120,120,3),dtype=np.uint8)
    frame[56:61,48:53]=(0,230,220)
    rec=BounceGapRecovery(30)
    for f,state in enumerate(['det','det','pred','det']):
        result=rec.observe(f,frame,dict(f=f,x=50.,y=45.+f*7,state=state,seg=1),f/30,0,Detector())
        assert result==[]
