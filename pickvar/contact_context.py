"""Image-space contact context; feet/body boxes alone cannot prove airborne balls."""
from __future__ import annotations

import cv2
import numpy as np


def _distance_to_segment(point, start, end):
    delta=end-start
    t=np.clip((point-start)@delta/max(1e-9,float(delta@delta)),0.,1.)
    return float(np.linalg.norm(point-(start+t*delta)))


def upper_body_overlap(point, people, ball_radius=None):
    """Flag overlap with confident torso/upper-arm landmarks, not whole boxes.

    Loose person boxes wrongly exclude floor bounces next to a player's feet
    or beside a torso. Keep leg/foot and empty box space eligible. Occlusion
    remains a heuristic; candidates still need independent validation.
    """
    point=np.asarray(point,float)
    radius=max(1.,float(ball_radius or 2.))
    for person in people:
        k=np.asarray(person.get('kpts',[]),float)
        if k.shape!=(17,3) or not np.isfinite(k).all():continue
        box=person['bbox'];height=max(1.,box[3]-box[1])
        if all(k[i,2]>=.5 for i in (5,6,11,12)):
            polygon=np.float32([k[i,:2] for i in (5,6,12,11)])
            if cv2.pointPolygonTest(polygon,tuple(point),True)>=-radius:
                return True
        for a,b in ((5,7),(6,8)):
            if min(k[a,2],k[b,2])<.5:continue
            if _distance_to_segment(point,k[a,:2],k[b,:2])<=max(4.,.05*height)+radius:
                return True
    return False


def result_poses(result):
    """Ultralytics Keypoints and bundled ONNX tensor share source coordinates."""
    if result.boxes is None or result.keypoints is None:
        return []
    def array(value):
        if hasattr(value,'cpu'):value=value.cpu()
        if hasattr(value,'numpy'):value=value.numpy()
        return np.asarray(value,float)
    boxes=array(result.boxes.xyxy)
    k=result.keypoints
    conf=getattr(k,'conf',None)
    if conf is not None and getattr(k,'xy',None) is not None:
        xy,conf=array(k.xy),array(conf)
    else:
        # BundledModel returns a raw (N,17,3) tensor, not a Keypoints
        # object. Do not silently drop its confidence or assume visibility.
        raw=array(k if isinstance(k,np.ndarray) else getattr(k,'data',k))
        if raw.ndim!=3 or raw.shape[-1]!=3:return []
        xy,conf=raw[...,:2],raw[...,2]
    if boxes.ndim!=2 or boxes.shape[-1]!=4 or xy.ndim!=3 or xy.shape[1:]!=(17,2) or conf.shape!=xy.shape[:2]:
        return []
    return list(zip(boxes,xy,conf))


def detect_contact_people(video, frames, model_path, *, device='cpu', imgsz=640):
    from .model_pool import load_yolo
    targets=set(map(int,frames));people={}
    if not targets:return people
    model=load_yolo(model_path)
    cap=cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():raise ValueError(f'Cannot open video: {video}')
        for f in range(max(targets)+1):
            ok,image=cap.read()
            if not ok:raise ValueError(f'Cannot decode frame {f}')
            if f not in targets:continue
            pred=model.predict(image,imgsz=imgsz,conf=.2,classes=[0],verbose=False,device=device)[0]
            rows=[]
            for i,box in enumerate(pred.boxes):
                rows.append(dict(bbox=box.xyxy[0].tolist(),conf=float(box.conf[0]),
                                 kpts=pred.keypoints.data[i].tolist() if pred.keypoints is not None else []))
            people[f]=rows
    finally:cap.release()
    return people
