"""Source-pixel ring measurements, separate from trajectory/VAR evidence."""
from collections import deque
import math

import cv2
import numpy as np


class BufferedMotionHistory:
    """Reject genuinely unchanged background patches across ALL search crops.

    Compare source pixels, not bounding-box jitter. Unknown/initial samples
    stay eligible; a real object moving across a logo remains eligible.
    """
    def __init__(self):
        self.frames = deque(maxlen=4)

    def reset(self):
        self.frames.clear()

    def changed(self, frame, xy, radius=3.):
        if len(self.frames) < 2:
            return None
        h,w=frame.shape[:2]
        x,y=map(round,xy)
        r=max(3,min(10,math.ceil(radius+2)))
        a,b,c,d=max(0,x-r),max(0,y-r),min(w,x+r+1),min(h,y+r+1)
        patch=frame[b:d,a:c]
        if not patch.size:
            return None
        comparisons=0
        for old in self.frames:
            if old.shape!=frame.shape:
                continue
            diff=cv2.absdiff(patch,old[b:d,a:c]).max(axis=2)
            comparisons+=1
            # A tiny ball can alter only a few original pixels.
            if np.count_nonzero(diff>=22)>=2 or np.max(diff)>=48:
                return True
        return False if comparisons>=2 else None

    def observe(self, frame):
        if self.frames and self.frames[-1].shape!=frame.shape:
            self.reset()
        self.frames.append(frame)


def ball_pixel_measurement(frame, xy, radius, *, search=None, motion=None, require_motion=False):
    """Fit a compact yellow/green ball component near an observed centre.

    No arbitrary circle size or colour-only ground-contact evidence. Return
    None on ambiguity, clipped components, or non-ball-shaped regions.
    """
    if radius is None or not math.isfinite(radius) or radius<=0:
        return None
    h,w=frame.shape[:2]
    cx,cy=map(float,xy)
    search=max(3.,min(12.,radius*1.25+2.)) if search is None else float(search)
    pad=math.ceil(search+max(3.,radius*2))
    x1,y1=max(0,math.floor(cx)-pad),max(0,math.floor(cy)-pad)
    x2,y2=min(w,math.ceil(cx)+pad+1),min(h,math.ceil(cy)+pad+1)
    crop=frame[y1:y2,x1:x2]
    if not crop.size:return None
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(17,72,120),(92,255,255))
    count,_,stats,centres=cv2.connectedComponentsWithStats(mask,8)
    proposals=[]
    for i in range(1,count):
        x,y,bw,bh,area=map(int,stats[i])
        if (x==0 or y==0 or x+bw>=crop.shape[1] or y+bh>=crop.shape[0]
                or area<2 or min(bw,bh)/max(bw,bh)<.48
                or area/(bw*bh)<.38):
            continue
        px,py=centres[i]+[x1,y1]
        dist=math.hypot(px-cx,py-cy)
        r=(bw+bh)/4.
        if dist>search or not max(.7,radius*.45)<=r<=max(1.8,radius*1.9):
            continue
        if require_motion and (motion is None or motion.changed(frame,(px,py),r) is not True):
            continue
        score=dist/max(1.,search)+.65*abs(math.log(r/radius))
        proposals.append((score,float(px),float(py),float(r)))
    proposals.sort()
    if not proposals or (len(proposals)>1 and proposals[1][0]-proposals[0][0]<.35):
        return None
    return proposals[0][1:]


def ring_fields(point, gap=None):
    if point and point.get('state')=='interp' and gap and gap['seg']==point['seg'] and math.dist(gap['xy'],(point['x'],point['y']))<=max(3.,gap['radius']+2.):
        return dict(ball_ring=gap['xy'],ball_radius_px=gap['radius'],ball_ring_source='verified_pixels')
    if not point or point.get('state')!='det':
        return dict(ball_ring=None,ball_radius_px=None,ball_ring_source=None)
    radius=point.get('display_radius_px',point.get('radius_px'))
    xy=point.get('display_xy',[point['x'],point['y']])
    return dict(ball_ring=list(xy) if radius is not None else None,ball_radius_px=radius,ball_ring_source="pixels" if point.get("display_xy") else "model")
