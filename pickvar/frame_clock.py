"""Match file annotations to presentation timestamps, without cumulative drift."""
import math


class FileFrameClock:
    def __init__(self,fps,start_frame=0):
        self.fps=max(1.,float(fps))
        self.start=int(start_frame)
        self.origin=None
        self.previous=None
        self.last_raw=None
        self.has_pts=False

    def time(self,frame,source_time):
        nominal=frame/self.fps
        valid=math.isfinite(source_time) and source_time>=0
        if self.origin is None:
            self.origin=source_time if valid and self.start==0 else 0.
        if valid and self.last_raw is not None and source_time>self.last_raw:
            self.has_pts=True
        value=source_time-self.origin if valid else nominal
        # Some OpenCV backends return zero for every frame. Use CFR fallback
        # in that case, but don't move a valid VFR sequence by a full frame on
        # each duplicate/non-monotonic PTS.
        if not self.has_pts and self.last_raw==source_time:
            value=nominal
        if self.previous is not None and value<=self.previous:
            value=max(self.previous+1e-6,nominal) if not self.has_pts else self.previous+1e-6
        self.previous=value
        self.last_raw=source_time if valid else self.last_raw
        return value
