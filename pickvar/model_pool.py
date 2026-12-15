"""Share inference weights, never trackers, between live connections."""
from contextlib import contextmanager
from pathlib import Path
from threading import RLock, local

_local=local()
_lock=RLock()
_models={}


class _LockedModel:
    def __init__(self,model):
        self._model=model
        self._lock=RLock()

    def __getattr__(self,name):return getattr(self._model,name)

    def predict(self,*args,**kwargs):
        # Auto device and explicit GPU 0 refer to the same backend. Passing
        # device=None after warm-up otherwise rebuilds Ultralytics' predictor.
        device=kwargs.get('device')
        if device is None:
            if hasattr(self,'_default_device'):kwargs['device']=self._default_device
            else:kwargs.pop('device',None)
        else:
            kwargs['device']=str(device)
            self._default_device=str(device)
        # Local recovery crops vary in aspect ratio. Fixed letterboxing keeps
        # their CUDA shapes warm without lowering the requested resolution.
        if isinstance(kwargs.get('imgsz'),int) and (kwargs['imgsz']<=640 or kwargs.get('classes') is not None):kwargs.setdefault('rect',False)
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if 'quantize' in DEFAULT_CFG_DICT and kwargs.pop('half',False):kwargs['quantize']=16
        # Ultralytics predictors own mutable buffers and must not overlap.
        with self._lock:return self._model.predict(*args,**kwargs)


@contextmanager
def shared_models():
    previous=getattr(_local,'shared',False)
    _local.shared=True
    try:yield
    finally:_local.shared=previous


def load_yolo(path):
    from .aicheckvar import BundledModel, FILES, ROOT
    for kind in ('ball', 'pose'):
        if Path(path).resolve() == ROOT / FILES[kind]:
            return BundledModel(kind)
    from ultralytics import YOLO
    if not getattr(_local,'shared',False):return YOLO(str(path))
    p=Path(path).resolve()
    key=(str(p),p.stat().st_mtime_ns if p.is_file() else None)
    with _lock:
        if key not in _models:
            # A replaced checkpoint must take effect on the next connection.
            for old in list(_models):
                if old[0]==key[0]:del _models[old]
            _models[key]=_LockedModel(YOLO(str(path)))
        return _models[key]


def warm_live_models(cfg,lane=None):
    """Load GPU kernels at server startup; no user's video is opened."""
    import cv2
    import numpy as np
    import torch
    from scipy.optimize import linear_sum_assignment  # load before first live frame
    from .config import resolve
    a=cfg['analyze']
    torch.set_num_threads(max(1,int(a.get('cpu_threads',4))))
    cv2.setNumThreads(2)
    if a.get('device')=='cpu' or not torch.cuda.is_available():return
    device=a.get('device') or '0'
    specs=[(a['ball_model'],a['ball_imgsz']),
           (a.get('side_ball_model','models/ball_side_primary.pt'),a['ball_imgsz']),
           (a['player'].get('person_model','yolo11m.pt'),a['player'].get('person_imgsz',960)),
           (a['player'].get('top_player_model','models/player_top_best.pt'),a['player'].get('top_imgsz',640)),
           (a['pose_model'],a['pose_imgsz'])]
    if lane=='ball':specs=specs[:2]
    elif lane=='scene':specs=specs[2:]
    with shared_models():
        for path,size in specs:
            path=resolve(path)
            if not path.is_file() or path.suffix in ('.onnx', '.gz'):continue
            model=load_yolo(path)
            sizes={size,640} if path.name==Path(a['player'].get('person_model','yolo11m.pt')).name else {size}
            if path.name in (Path(a['ball_model']).name,Path(a.get('side_ball_model','models/ball_side_primary.pt')).name):sizes.update({512,int(a.get('live_ball_imgsz',1280))})
            for sample_size in sizes:
                for shape in ((1920,1080,3),(1080,1920,3),(640,640,3)):
                    model.predict(np.zeros(shape,np.uint8),imgsz=sample_size,device=device,half=True,verbose=False)

    # Keep checkpoint weights and kernels warm, release unused warm-up buffers.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
