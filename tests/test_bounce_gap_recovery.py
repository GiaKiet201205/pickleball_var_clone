import numpy as np
from pickvar.bounce_gap_recovery import BounceGapRecovery


class Detector:
    conf=.05
    def _predict(self, crop, imgsz, conf=None):
        # Coordinates in the original crop (left/top clipped to zero).
        self._last_sizes=[(50.,58.,2.)]
        return [(50.,58.,.8)]


def test_gap_recovery_requires_same_segment_and_actual_detector():
    frame=np.zeros((120,120,3),dtype=np.uint8)
    rec=BounceGapRecovery(30)
    detector=Detector()
    def p(f,y,state='det',seg=1):
        return dict(f=f,x=50.,y=y,state=state,seg=seg,radius_px=2.)
    assert rec.observe(0,frame,p(0,45),0,0,detector)==[]
    assert rec.observe(1,frame,p(1,52),1/30,0,detector)==[]
    assert rec.observe(2,frame,p(2,59,'pred'),2/30,0,detector)==[]
    recovered=rec.observe(3,frame,p(3,64),3/30,0,detector)
    assert len(recovered)==1 and recovered[0][0]['f']==2
    assert recovered[0][0]['state']=='det'
    assert recovered[0][0]['recovery']=='buffered_roi'
    rec.observe(4,frame,p(4,70,'pred'),4/30,0,detector)
    assert rec.observe(5,frame,p(5,75,seg=2),5/30,0,detector)==[]
    rec.observe(6,frame,p(6,78,'pred',seg=2),6/30,0,detector)
    assert rec.observe(7,frame,p(7,80,seg=2),7/30,1,detector)==[]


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
