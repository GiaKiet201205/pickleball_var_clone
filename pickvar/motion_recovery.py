"""Color-independent image measurements anchored to known neural ball tracks.

Foreground components are not YOLO detections or ground-contact confirmations.
They are explicitly tagged image_det and only support review candidates.
"""
from __future__ import annotations

import bisect
import math

import cv2
import numpy as np

from .ball_refinement import recovery_roi, extend_measured_tracks


def component_candidates(gray, background, mask, origin=(0,0), scale=1.):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    found=[]
    for j in range(1,count):
        x,y,w,h,area=map(int,stats[j])
        if not max(2,2*scale*scale)<=area<=150*scale*scale:continue
        if min(w,h)<1 or max(w,h)>35*scale or max(w,h)/min(w,h)>8:continue
        inside=labels[y:y+h,x:x+w]==j
        observed=gray[y:y+h,x:x+w].astype(float)
        reference=background[y:y+h,x:x+w].astype(float)
        contrast=float(np.mean(np.abs(observed-reference)[inside]))
        if contrast<20:continue
        px,py=centers[j]
        found.append(dict(x=float(origin[0]+px),y=float(origin[1]+py),
                          conf=min(.95,contrast/120),motion_contrast=contrast,
                          model_conf=None,radius_px=max(.5,min(w,h)/2),
                          measurement_source='motion_component'))
    return found


def recover_motion_points(result, *, max_anchor_s=.6, max_extension_s=.45, progress=None):
    anchors=sorted((p for p in result['ball'] if p.get('state')=='det'),key=lambda p:p['f'])
    if not anchors:return list(result['ball']),{}
    keys=[p['f'] for p in anchors];fps=result['fps'];raw={}
    cap=cv2.VideoCapture(result['video'])
    model=cv2.createBackgroundSubtractorMOG2(history=100,varThreshold=25,detectShadows=False)
    previous_small=None;last_time=-1.;active_scene=None
    try:
        if not cap.isOpened():raise ValueError(f"Cannot open video: {result['video']}")
        for f in range(result['frames']):
            ok,image=cap.read()
            if not ok:raise ValueError(f'Cannot read frame {f}')
            time=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(time) or time<=last_time:time=max(f/fps,last_time+1/fps)
            last_time=time
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            small=cv2.resize(gray,(64,36)).astype(float)
            cut=previous_small is not None and np.mean(abs(small-previous_small))>25
            previous_small=small
            k=bisect.bisect_left(keys,f);neighbors=anchors[max(0,k-3):k+3]
            anchor=min(neighbors,key=lambda p:abs(p['f']-f))
            if cut or active_scene!=anchor['scene']:
                model=cv2.createBackgroundSubtractorMOG2(history=100,varThreshold=25,detectShadows=False)
                active_scene=anchor['scene']
            mask=model.apply(gray,learningRate=.02);background=model.getBackgroundImage()
            raw[f]=dict(t=time,scene=anchor['scene'],geometry_epoch=anchor.get('geometry_epoch',0),candidates=[])
            if abs(anchor['f']-f)<=max_anchor_s*fps and background is not None and not cut:
                a,b,c,d=recovery_roi(anchor,neighbors,f,image.shape[1],image.shape[0],fps)
                raw[f]['candidates']=component_candidates(gray[b:d,a:c],background[b:d,a:c],mask[b:d,a:c],
                                                         origin=(a,b),scale=image.shape[1]/1280.)
            if progress is not None and f%500==0:progress(f,result['frames'])
    finally:cap.release()
    points=extend_measured_tracks(result,raw,max_extension_s=max_extension_s)
    return points,raw
