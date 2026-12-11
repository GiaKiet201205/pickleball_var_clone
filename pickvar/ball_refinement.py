"""Bounded measurement extensions anchored to existing neural ball segments."""
from __future__ import annotations

import math
import numpy as np


def recovery_roi(anchor, neighbors, frame, width, height, fps):
    """Broad bounded crop around measured motion, with room for a bounce turn."""
    scale = width/1280.
    same = [p for p in neighbors if (p['seg'], p['scene']) == (anchor['seg'], anchor['scene']) and p['f'] != anchor['f']]
    velocity = np.zeros(2)
    if same:
        other = min(same, key=lambda p: abs(p['f']-anchor['f']))
        velocity = (np.array([other['x'], other['y']])-np.array([anchor['x'], anchor['y']]))/(other['f']-anchor['f'])
    delta = frame-anchor['f']
    center = np.array([anchor['x'], anchor['y']])+velocity*delta
    center = np.clip(center, [0,0], [width-1,height-1])
    radius = min(320*scale, 160*scale+1.5*np.linalg.norm(velocity)*abs(delta))
    lo = np.maximum(0, np.floor(center-radius).astype(int))
    hi = np.minimum([width,height], np.ceil(center+radius).astype(int))
    return int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])



def extend_measured_tracks(result, raw, *, max_extension_s=.45, min_conf=.1):
    """Add short model-confirmed paths to existing segments without replacing them.

    Preserve all baseline observations. Anchor expansions stop at any original
    observation or scene/geometry boundary, never bridge disconnected segments.
    Isolated proposals cannot extend a segment; at least two new measurements
    must support a short continuation. Missing samples remain missing.
    """
    raw={int(f):r for f,r in raw.items()}
    originals={p['f']:dict(p) for p in result['ball'] if p.get('state')=='det'}
    additions={};fps=result['fps'];scale=result['image_size'][0]/1280.
    limit=max(2,round(max_extension_s*fps))
    for anchor in sorted(originals.values(),key=lambda p:p['f']):
        for direction in (-1,1):
            # Interior measured neighbors need no extension.
            if anchor['f']+direction in originals:continue
            path=[];last=anchor;velocity=None;missed=0
            for step in range(1,limit+1):
                f=anchor['f']+direction*step
                if f<0 or f>=result['frames'] or f in originals:break
                info=raw.get(f)
                if info is None:continue
                if info['scene']!=anchor['scene'] or info.get('geometry_epoch',0)!=anchor.get('geometry_epoch',0):break
                dt=abs(info['t']-last['t'])
                if dt<=0 or dt>.15:break
                elapsed=abs(info['t']-anchor['t'])
                if elapsed>max_extension_s:break
                target=np.array([last['x'],last['y']])
                if velocity is not None:target=target+velocity*dt
                max_travel=45*scale*dt*60
                eligible=[]
                for c in info['candidates']:
                    if c['conf']<min_conf:continue
                    point=np.array([c['x'],c['y']]);distance=float(np.linalg.norm(point-[last['x'],last['y']]))
                    if distance>max_travel:continue
                    residual=float(np.linalg.norm(point-target))
                    gate=max(15*scale,.8*max_travel)
                    if velocity is not None and residual>gate:continue
                    score=residual/gate-.5*c['conf']
                    eligible.append((score,c))
                if not eligible:
                    missed+=1
                    if missed>2:break
                    continue
                eligible.sort(key=lambda p:p[0])
                # Two near-equal proposals at distinct locations are ambiguous.
                if len(eligible)>1 and eligible[1][0]-eligible[0][0]<.1:
                    break
                c=eligible[0][1]
                is_image = c.get('measurement_source') == 'motion_component'
                p=dict(c,f=f,t=info['t'],scene=anchor['scene'],seg=anchor['seg'],
                       state='image_det' if is_image else 'det',
                       geometry_epoch=anchor.get('geometry_epoch',0),
                       measurement_source='motion_component' if is_image else 'model_roi_extension')
                vector=(np.array([p['x'],p['y']])-np.array([last['x'],last['y']]))/dt
                velocity=vector;last=p;path.append(p);missed=0
            if len(path)<2:continue
            if np.linalg.norm(np.array([path[-1]['x'],path[-1]['y']])-[anchor['x'],anchor['y']]) < 3*scale:
                continue
            for p in path:
                previous=additions.get(p['f'])
                if previous is None or p['conf']>previous['conf']:
                    additions[p['f']]=p
    return [dict(p) for _,p in sorted({**additions,**originals}.items())]

