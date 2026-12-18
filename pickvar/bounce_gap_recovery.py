"""Bounded, measured ROI backfill for uploaded sequential VAR.

Only fill a short gap bracketed by real detections of the same segment.
The images are original-resolution crops held in RAM, never written to disk.
A recovery is a detector observation, not a predicted floor contact.
"""
from collections import deque, Counter
import numpy as np


class BounceGapRecovery:
    def __init__(self, fps, max_gap=4, extra_per_second=6, imgsz=640, min_conf=.025, context_px=512):
        self.fps=max(1.,float(fps))
        self.max_gap=max(1,int(max_gap))
        self.extra_per_second=max(1,int(extra_per_second))
        self.imgsz=max(640,int(imgsz));self.min_conf=max(.01,min(.06,float(min_conf)))
        self.context_px=max(128,min(640,int(context_px)))
        self.calls=deque()
        self.stats=Counter()
        self.reset()

    def reset(self):
        self.anchor=None
        self.previous=None
        self.pending=[]
        self.scene=None
        self.anchor_image=None
        self.display_pixels=[]

    def observe(self, f, frame, point, time, scene, detector, corners=None):
        self.display_pixels=[]
        if self.scene!=scene:
            self.reset()
            self.scene=scene
        if point is None:
            self.pending=[]
            self.anchor=None
            self.previous=None
            self.anchor_image=None
            return []
        if point.get('state')=='det':
            new=dict(point,t=time)
            recovered=[]
            if self.pending and self.anchor is not None:
                recovered=self._recover(new,detector,frame)
            self.previous,self.anchor=self.anchor,new
            self.anchor_image=frame
            self.pending=[]
            return recovered
        if point.get('state')!='pred' or self.anchor is None:
            return []
        gap=f-self.anchor['f']
        if point.get('seg')!=self.anchor.get('seg') or not 1<=gap<=self.max_gap:
            self.pending=[]
            return []
        # Restrict costly rechecks to a moving tracked ball in/near the court.
        # A margin allows OUT bounces and a high ball in the far half.
        a=np.array([self.anchor['x'],self.anchor['y']],float)
        p=np.array([point['x'],point['y']],float)
        if not np.isfinite(p).all():return []
        if corners is not None:
            c=np.asarray(corners,float)
            if c.shape==(4,2):
                lo,hi=c.min(axis=0),c.max(axis=0)
                pad=np.maximum(50.,(hi-lo)*.30)
                if np.any(p<lo-pad) or np.any(p>hi+pad):return []
        if self.previous is None or self.previous.get('seg')!=point.get('seg'):
            return []
        prev=np.array([self.previous['x'],self.previous['y']],float)
        speed=float(np.linalg.norm(a-prev))/max(1,self.anchor['f']-self.previous['f'])
        if speed<.7:return []
        # Enclose both the incoming extrapolation and the last observed ball;
        # after a bounce, the real point may be behind the prediction.
        h,w=frame.shape[:2]
        extent=float(np.max(np.abs(a-p)))+96.
        if extent>640:return []
        side=max(self.context_px,int(np.ceil(extent)))
        center=(a+p)/2
        lo=np.maximum(0,np.floor(center-side/2).astype(int))
        hi=np.minimum([w,h],lo+side)
        if np.any(hi-lo<24) or np.any(hi-lo>640):return []
        self.pending.append((f,time,lo,frame[lo[1]:hi[1],lo[0]:hi[0]].copy()))
        self.stats['cached_frames']+=1
        return []

    def _recover(self, end, detector, end_image):
        start=self.anchor
        span=end['f']-start['f']
        if start.get('seg')!=end.get('seg') or not 2<=span<=self.max_gap+1:
            return []
        a=np.array([start['x'],start['y']],float)
        b=np.array([end['x'],end['y']],float)
        speed=float(np.linalg.norm(b-a))/span
        if not np.isfinite(speed) or speed>100.:return []
        incoming_speed=speed
        if self.previous is not None and self.previous.get('seg')==start.get('seg'):
            prev=np.asarray([self.previous['x'],self.previous['y']],float)
            incoming_speed=max(speed,float(np.linalg.norm(a-prev))/max(1.,start['f']-self.previous['f']))
        while self.calls and end['f']-self.calls[0]>=self.fps:
            self.calls.popleft()
        available=self.extra_per_second-len(self.calls)
        recovered=[]
        # Display-only pixel measurements can bridge short model misses.
        # Both endpoints must have independently localized ball pixels.
        from .ball_pixels import BufferedMotionHistory,ball_pixel_measurement
        if (self.anchor_image is not None and start.get('display_radius_px') is not None
                and end.get('display_radius_px') is not None and speed>=.8):
            for f,t,lo,crop in self.pending:
                fraction=(f-start['f'])/span
                expected=a+(b-a)*fraction-lo
                radius=(1-fraction)*start['display_radius_px']+fraction*end['display_radius_px']
                x,y=lo;h,w=crop.shape[:2]
                motion=BufferedMotionHistory()
                motion.observe(self.anchor_image[y:y+h,x:x+w])
                motion.observe(end_image[y:y+h,x:x+w])
                fit=ball_pixel_measurement(crop,expected,radius,search=max(2.,min(5.,radius+1.)),
                    motion=motion,require_motion=True)
                if fit is not None:
                    px,py,r=fit
                    self.display_pixels.append(dict(f=f,seg=start['seg'],xy=[px+int(x),py+int(y)],radius=r))
        # Check central frames first: they are most likely to contain the turn.
        for f,t,lo,crop in sorted(self.pending,key=lambda p:abs(p[0]-(start['f']+end['f'])/2)):
            if available<=0:
                self.stats['budget_skipped']+=1
                continue
            self.calls.append(end['f']);available-=1
            self.stats['inference_frames']+=1
            expected=a+(b-a)*((f-start['f'])/span)
            # Endpoints can nearly coincide around a bounce. The incoming
            # motion must still allow the tip of the V away from their chord.
            gate=min(40.,max(8.,6.+incoming_speed*span*.42))
            local_expected=expected-lo
            # Original pixels, with a larger inference size for small/blurry balls.
            candidates=detector._predict(crop,self.imgsz,conf=self.min_conf)
            sizes=list(getattr(detector,'_last_sizes',[]))
            ranked=[]
            motion_history=BufferedMotionHistory()
            if self.anchor_image is not None:
                h,w=crop.shape[:2];lx,ly=lo
                motion_history.observe(self.anchor_image[ly:ly+h,lx:lx+w])
                motion_history.observe(end_image[ly:ly+h,lx:lx+w])
            for x,y,conf in candidates:
                point=np.array([x,y],float)+lo
                dist=float(np.linalg.norm(point-expected))
                if conf<self.min_conf or dist>gate:continue
                changed=motion_history.changed(crop,(x,y))
                if changed is False:continue
                radius=next((r for sx,sy,r in sizes if abs(sx-x)<.01 and abs(sy-y)<.01),None)
                anchors=[p.get('radius_px') for p in (start,end) if p.get('radius_px') is not None]
                if radius is not None and anchors:
                    typical=float(np.median(anchors))
                    if not max(.8,typical*.35)<=radius<=max(3.,typical*2.8):continue
                if conf<max(.06,float(detector.conf)):
                    # Weak detections need two reliable model anchors plus
                    # changing source pixels and an independent compact blob.
                    if (span>4 or min(start.get('conf',0),end.get('conf',0))<.1
                            or changed is not True or radius is None or not anchors):continue
                    pixels=ball_pixel_measurement(crop,(x,y),radius,search=max(3.,2*radius))
                    if pixels is None or np.hypot(pixels[0]-x,pixels[1]-y)>max(2.,radius):continue
                    self.stats['weak_roi_eligible']+=1
                ranked.append((dist/gate-.65*conf,point,float(conf),radius))
            ranked.sort(key=lambda p:p[0])
            if not ranked:continue
            best=ranked[0]
            if any(np.linalg.norm(p[1]-best[1])>3. and p[0]-best[0]<.18 for p in ranked[1:]):
                self.stats['ambiguous_frames']+=1
                continue
            _,xy,conf,radius=best
            from .ground_contact import ball_shadow,ball_blur_axis
            point=dict(f=f,t=t,x=float(xy[0]),y=float(xy[1]),conf=conf,state='det',
                       seg=start['seg'],radius_px=radius,recovery='buffered_roi')
            local=xy-lo
            fit=ball_pixel_measurement(crop,local,radius)
            if fit is not None:
                point['display_xy']=[fit[0]+int(lo[0]),fit[1]+int(lo[1])]
                point['display_radius_px']=fit[2]
            recovered.append((point,ball_shadow(crop,local),ball_blur_axis(crop,local)))
            self.stats['recovered_frames']+=1
        return sorted(recovered,key=lambda item:item[0]['f'])
