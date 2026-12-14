"""One-time baseline court calibration for a fixed live camera."""
from collections import deque
import cv2
import numpy as np
from .court_detection import DetectedCourt, detect_court_from_lines
from .camera_background import BackgroundAnchor


class FixedCourtLock:
    def __init__(self, warmup_s=20., stable_s=5., interval_s=.5, min_quality=.72,
                 tolerance=.006, guard_s=4., detector=None):
        self.warmup_s=max(0.,float(warmup_s))
        self.stable_s=max(0.,float(stable_s))
        self.interval_s=max(.1,float(interval_s))
        self.min_quality=float(min_quality)
        self.tolerance=float(tolerance)
        self.guard_s=max(0.,float(guard_s))
        self.detector=detector or detect_court_from_lines
        self.background=BackgroundAnchor(max_width=480) if self.guard_s else None
        self.epoch=-1
        self.reset()

    def reset(self):
        self.epoch+=1
        self.started=None
        self.last_check=None
        self.last_guard=None
        self.samples=deque(maxlen=max(12,int(self.stable_s/self.interval_s)+5))
        self.snapshot=None
        self.preview=None
        self.elapsed=0.
        self.stable_elapsed=0.
        if self.background is not None:self.background.reset()

    def update(self,t,frame):
        """After lock, never invoke line detection or modify the frozen polygon."""
        if self.started is None:self.started=t
        self.elapsed=max(0.,t-self.started)
        if self.snapshot is not None:
            # Optional inexpensive camera-continuity check, not a court refit.
            if self.background is not None and self.background.descriptors is not None and t-self.last_guard>=self.guard_s:
                self.last_guard=t
                check=self.background.verify(frame)
                if check.get('reason')=='camera_moved_too_far' or (check.get('verified') and check.get('displacement_px',0.)>4.):
                    self.reset()
                    self.started=t
                    return None,True
            return self.snapshot,False
        if self.last_check is not None and t-self.last_check<self.interval_s-1e-6:
            return None,False
        if self.last_check is not None and t-self.last_check>max(2.,self.interval_s*3):
            self.samples.clear()
        self.last_check=t
        d=self.detector(frame)
        h,w=frame.shape[:2]
        corners=np.asarray(d.corners,np.float32) if d is not None else None
        valid=(d is not None and not d.supports.get('side_on') and d.quality>=self.min_quality
               and corners.shape==(4,2) and np.isfinite(corners).all()
               and cv2.isContourConvex(corners) and abs(cv2.contourArea(corners))>=.01*w*h
               and (corners>=0).all() and (corners[:,0]<w).all() and (corners[:,1]<h).all())
        if not valid:
            self.samples.clear();self.preview=None;self.stable_elapsed=0.
            return None,False
        limit=self.tolerance*float(np.hypot(w,h))
        # New detections must agree with all samples, not just the previous
        # frame. This prevents incremental drift toward the wrong line.
        if any(float(np.linalg.norm(corners-old.corners,axis=1).max())>limit for _,old in self.samples):
            self.samples.clear()
        self.samples.append((t,d))
        median=np.median([old.corners for _,old in self.samples],axis=0).astype(np.float32)
        self.preview=median.tolist()
        self.stable_elapsed=t-self.samples[0][0]
        required=max(3,int(np.ceil(self.stable_s/self.interval_s)))
        if self.elapsed<self.warmup_s or self.stable_elapsed+1e-6<self.stable_s or len(self.samples)<required:
            return None,False
        best=max((old for _,old in self.samples),key=lambda old:old.quality)
        spread=max(float(np.linalg.norm(old.corners-median,axis=1).max()) for _,old in self.samples)
        frozen=DetectedCourt(median,float(np.median([old.quality for _,old in self.samples])),
                             dict(best.supports),max(spread,max(float(old.pixel_uncertainty) for _,old in self.samples)))
        projection=frozen.projection()
        self.snapshot=dict(H=projection.H.tolist(),corners=median.tolist(),corner_scope='full',
            quality=frozen.quality,scope='full',view='side',orientation='baseline',
            source='automatic_white_lines',uncertainty_m=projection.meta['uncertainty_m'],
            fit_rms_cm=None,geometry_stabilized=True,geometry_epoch=self.epoch,
            geometry_held=False,court_locked=True)
        self.last_guard=t
        if self.background is not None:self.background.set_reference(frame,median)
        return self.snapshot,True

    def status(self):
        locked=self.snapshot is not None
        return dict(ready=locked,locked=locked,scope='full',
            stability='fixed' if locked else 'calibrating',
            elapsed_s=round(self.elapsed,1),warmup_s=self.warmup_s,
            stable_s=round(self.stable_elapsed,1),required_stable_s=self.stable_s,
            samples=len(self.samples),
            source='automatic_white_lines' if locked else None,
            message=('Đã khóa toàn sân · chỉ phân tích bóng và điểm chạm đất' if locked else
                     f'Đang hiệu chuẩn sân {self.elapsed:.1f}/{self.warmup_s:g}s · ổn định {self.stable_elapsed:.1f}/{self.stable_s:g}s'))
