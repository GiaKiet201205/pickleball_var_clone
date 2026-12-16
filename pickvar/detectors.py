"""Bọc model YOLO: phát hiện bóng + người chơi (hỗ trợ cả góc thường và góc Bird's-eye)."""
from __future__ import annotations
from pathlib import Path

COCO_SPORTS_BALL = 32


def _use_half(device) -> bool:
    if device == "cpu":
        return False
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _classes(model, role, default):
    names = getattr(model, 'names', None)
    if isinstance(names, (tuple, list)):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or len(names) <= 1:
        return default
    aliases = {'ball': {'ball', 'pickleball', 'sports ball', 'pickleball ball'},
               'person': {'person', 'player', 'pickleball player'}}
    ids = [int(i) for i, name in names.items()
           if str(name).lower().strip().replace('_', ' ').replace('-', ' ') in aliases[role]]
    if not ids:
        raise ValueError(f"Model nhiều lớp thiếu nhãn {role}: {names}")
    return ids


class BallDetector:
    def __init__(self, model_path, imgsz=1280, conf=0.15, device=None, allow_generic=False):
        from .model_pool import load_yolo
        p = Path(model_path)
        if p.is_file():
            self.model = load_yolo(str(p))
            self.classes = _classes(self.model, 'ball', None)
            self.note = f"model bóng: {p.name}"
        elif allow_generic:
            self.model, self.classes = load_yolo("yolo11s.pt"), [COCO_SPORTS_BALL]
            self.note = f"CHƯA CÓ {p} -> dùng tạm yolo11s COCO 'sports ball' (độ chính xác thấp)"
        else:
            raise FileNotFoundError(f"Thiếu model bóng: {p}. Cần weights YOLO đã train; COCO fallback mặc định bị tắt.")
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self.tiles_enabled = False
        self.tile_imgsz = 960
        self.tile_trigger_conf = .45
        self.tile_overlap = .20
        self.last_detection_stats = {}
        self.half = _use_half(device)
        self._static_regions = []
        self.background = None

    def prepare_video(self, video, max_frames=0):
        import cv2
        import numpy as np
        cap = cv2.VideoCapture(str(video))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.
            stop = min(total-1, round(2*fps))
            if max_frames:
                stop = min(stop,max_frames-1)
            # Too short a sample cannot distinguish a ball from the background.
            if stop < 5:return
            samples=[]
            for f in np.unique(np.linspace(0,stop,7).astype(int)):
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(f))
                ok,frame=cap.read()
                if ok:samples.append(frame)
            if len(samples)<5:return
            background=np.median(np.stack(samples),axis=0).astype(np.uint8)
            height,width=background.shape[:2]
            self.background = background
            self._static_regions=[]
            for x,y,conf in self._predict(background,self.imgsz):
                if conf<.25:continue
                a,b=max(0,round(x)-7),max(0,round(y)-7)
                c,d=min(width,round(x)+8),min(height,round(y)+8)
                self._static_regions.append((x,y,(a,b,c,d),background[b:d,a:c].astype(float)))
        finally:
            cap.release()

    def _global_candidates(self, frame):
        points = self._predict(frame, self.imgsz)
        if getattr(self, 'use_still_filter', False):
            if getattr(self, 'still', None) is None:
                from .aicheckvar import StillObjects
                self.still = StillObjects()
            self.still.observe(points)
            return [p for p in points if not self.still.stationary(*p[:2])]
        return points

    def _filter_static(self, frame, detections):
        import numpy as np
        kept=[]
        background = getattr(self,'background',None)
        for x,y,conf in detections:
            if getattr(self, 'still', None) is not None and self.still.stationary(x, y):
                continue
            stationary=False
            if background is not None and background.shape == frame.shape:
                height,width = frame.shape[:2]
                a,b=max(0,round(x)-7),max(0,round(y)-7)
                c,d=min(width,round(x)+8),min(height,round(y)+8)
                delta=np.abs(frame[b:d,a:c].astype(float)-background[b:d,a:c].astype(float))
                if delta.size:
                    if np.count_nonzero(delta.max(axis=2)>25) < 3:
                        continue
                    reference = background[b:d,a:c].astype(float).ravel()
                    observed = frame[b:d,a:c].astype(float).ravel()
                    # Intro fades change brightness but leave logo texture fixed.
                    if reference.std()>10 and observed.std()>3:
                        rc,oc = reference-reference.mean(),observed-observed.mean()
                        correlation=float(np.dot(rc,oc)/max(1e-9,np.linalg.norm(rc)*np.linalg.norm(oc)))
                        if correlation>.985:
                            continue
                    # Real moving evidence overrides a coincident static proposal.
                    kept.append((x,y,conf))
                    continue
            for sx,sy,(a,b,c,d),reference in getattr(self,'_static_regions',[]):
                if (x-sx)**2+(y-sy)**2>16**2:continue
                patch=frame[b:d,a:c]
                if patch.shape==reference.shape and np.abs(patch.astype(float)-reference).mean()<8.:
                    stationary=True;break
            if not stationary:kept.append((x,y,conf))
        return kept

    def _predict(self, frame, imgsz, conf=None):
        kw = dict(imgsz=imgsz, conf=self.conf if conf is None else conf, verbose=False, max_det=getattr(self,'buffered_max_det',10),
                  classes=self.classes)
        if self.half:
            kw['half'] = True
        if self.device:
            kw["device"] = self.device
        r = self.model.predict(frame, **kw)[0]
        out = []
        self._last_sizes=[]
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            out.append(((x1 + x2) / 2, (y1 + y2) / 2, float(b.conf[0])))
            self._last_sizes.append(((x1+x2)/2,(y1+y2)/2,max(1.,min(x2-x1,y2-y1)/2)))
        return out

    def rescue_missing(self, frame, prediction, players):
        from .aicheckvar import recover_ball
        match = recover_ball(frame, prediction, players)
        if match is None:
            return []
        x, y, score, radius = match
        kept = self._filter_static(frame, [(x, y, score)])
        if kept:
            self._frame_sizes = [(x, y, radius)]
        return kept

    def radius_at(self, point):
        sizes=getattr(self,'_frame_sizes',[])
        if not sizes:return None
        closest=min(sizes,key=lambda p:(p[0]-point[0])**2+(p[1]-point[1])**2)
        return float(closest[2]) if (closest[0]-point[0])**2+(closest[1]-point[1])**2<=9 else None

    def configure_ball_search(self, cfg):
        self.use_still_filter = cfg.get('aicheckvar', {}).get('still_objects', False)
        self.tiles_enabled = bool(cfg.get('ball_tiles', False))
        self.tile_imgsz = int(cfg.get('ball_tile_imgsz', 960))
        self.tile_trigger_conf = float(cfg.get('ball_tile_trigger_conf', .45))
        self.tile_overlap = min(.45,max(0.,float(cfg.get('ball_tile_overlap', .20))))
        self.model_roi_only=bool(cfg.get('ball_model_roi_recovery',False))
        self.buffered_far_roi=bool(cfg.get('buffered_far_roi',True))
        self.buffered_far_roi_imgsz=max(640,int(cfg.get('buffered_far_roi_imgsz',1280)))
        self.buffered_motion_filter=bool(cfg.get('buffered_motion_filter',True))
        self.buffered_max_det=24 if cfg.get('buffered_fast',False) else 10

    def _tile_candidates(self, frame):
        """Four overlapping crops, remapped into original image coordinates."""
        if not hasattr(self,'_frame_sizes'):self._frame_sizes=[]
        h,w=frame.shape[:2]
        tw=min(w,max(32,round(w*(.5+self.tile_overlap/2))))
        th=min(h,max(32,round(h*(.5+self.tile_overlap/2))))
        if tw==w and th==h:return []
        candidates=[]
        for x,y in sorted(set((x,y) for x in (0,w-tw) for y in (0,h-th))):
            for px,py,c in self._predict(frame[y:y+th,x:x+tw],self.tile_imgsz):
                candidates.append((float(px+x),float(py+y),float(c)))
            self._frame_sizes.extend((px+x,py+y,r) for px,py,r in getattr(self,'_last_sizes',[]))
        return candidates

    @staticmethod
    def _deduplicate(points, radius=6.):
        kept=[]
        for p in sorted(points,key=lambda p:p[2],reverse=True):
            if all((p[0]-q[0])**2+(p[1]-q[1])**2>radius**2 for q in kept):
                kept.append(p)
        return kept

    def model_candidates(self, frame):
        """Raw model evidence, before any background or motion heuristic."""
        full=self._global_candidates(frame)
        self._frame_sizes=list(getattr(self,'_last_sizes',[]))
        tiled=[]
        use_tiles=getattr(self,'tiles_enabled',False) and max((p[2] for p in full),default=0.)<getattr(self,'tile_trigger_conf',.45)
        if use_tiles:tiled=self._tile_candidates(frame)
        merged=self._deduplicate(full+tiled) if tiled else list(full)
        self.last_detection_stats=dict(full_candidates=len(full),tile_candidates=len(tiled),
                                       tiled=bool(use_tiles),raw_candidates=len(merged))
        return merged

    def __call__(self, frame):
        raw=self.model_candidates(frame)
        points=self._filter_static(frame,raw)
        self.last_detection_stats.update(filtered_candidates=len(points),removed_static=len(raw)-len(points))
        recovery=getattr(self,'side_recovery',None)
        if recovery is not None:points.extend(recovery.update(frame,points))
        return points

    def stream_frame(self,frame,tracker,force_full=False):
        """Crop first around measured motion; periodically recheck the full image."""
        import numpy as np
        if not force_full and tracker.kf is not None and tracker.missed<=2:
            velocity=np.asarray(tracker.kf.s[2:])*getattr(tracker,'current_dt',1.)
            centre=np.asarray(tracker.kf.s[:2])+velocity
            radius=min(240.,max(72.,64.+1.5*np.linalg.norm(velocity)))
            height,width=frame.shape[:2]
            lo=np.maximum(0,np.floor(centre-radius).astype(int))
            hi=np.minimum([width,height],np.ceil(centre+radius).astype(int))
            if np.all(hi-lo>=24):
                crop=frame[lo[1]:hi[1],lo[0]:hi[0]]
                found=self._filter_static(frame,[(float(x+lo[0]),float(y+lo[1]),c) for x,y,c in self._predict(crop,512)])
                strong=sorted((d for d in found if d[2]>=max(.45,self.conf)),key=lambda d:d[2],reverse=True)
                if strong and (len(strong)==1 or strong[0][2]-strong[1][2]>=.15):
                    self._frame_sizes=[(x+lo[0],y+lo[1],r) for x,y,r in getattr(self,'_last_sizes',[])]
                    self.live_ball_path='measured_crop';return strong
        self.live_ball_path='full_frame'
        return self(frame)

    def scheduled_live_frame(self,frame,engine,global_due=False,corners=None,roi_imgsz=512,frame_gap=1):
        """Exactly one YOLO call per received frame. No crop-to-full fallback."""
        import numpy as np
        h,w=frame.shape[:2]
        if global_due:
            self.live_ball_path='full_frame'
            points=self._global_candidates(frame)
            self._frame_sizes=list(getattr(self,'_last_sizes',[]))
            return self._filter_static(frame,points)
        prediction=engine.predict_roi(min_radius=160.,max_radius=256.)
        roi=None
        if prediction is not None:
            cx,cy,r=prediction
            track=next((tr for tr in engine.tracker.tracks if tr.id==engine.main_id and not tr.dead),None)
            if track is not None:
                cx+=float(track.kf.s[2])*max(0.,frame_gap-1)
                cy+=float(track.kf.s[3])*max(0.,frame_gap-1)
            side=max(1,min(512,w,h,round(2*r+24*max(0,frame_gap-1))))
            x=max(0,min(w-side,round(cx-side/2)));y=max(0,min(h-side,round(cy-side/2)))
            roi=(x,y,x+side,y+side)
        if roi is None:
            # Scan overlapping original-resolution windows across court + apron,
            # including the far baseline and the outside lines for OUT balls.
            if corners is not None:
                p=np.asarray(corners,float);lo=p.min(axis=0);hi=p.max(axis=0)
                pad=np.maximum([96,120],(hi-lo)*.18)
                lo=np.maximum([0,0],lo-pad);hi=np.minimum([w,h],hi+pad)
            else:lo=np.array([0,0]);hi=np.array([w,h])
            side=max(1,min(512,w,h))
            def starts(a,b,n):
                start=max(0,min(n-side,int(a)));end=max(start,min(n-side,int(b)-side))
                return np.linspace(start,end,max(1,int(np.ceil((end-start)/max(1,side*.70)))+1)).round().astype(int)
            xs=starts(lo[0],hi[0],w);ys=starts(lo[1],hi[1],h)
            tiles=[(int(x),int(y)) for y in ys for x in xs]
            step=getattr(self,'_live_scan_step',0);self._live_scan_step=step+1
            x,y=tiles[step%len(tiles)];roi=(x,y,x+side,y+side)
            self.live_ball_path='search_tile'
        else:self.live_ball_path='measured_crop'
        x,y,x2,y2=roi
        # Keep small far-court balls at original pixel resolution and upsample
        # only the local crop; do not increase the number of model calls.
        if prediction is not None:
            last_radius=self.radius_at([cx,cy]) if hasattr(self,'radius_at') else None
            if last_radius is not None and 0<last_radius<=2.5:
                roi_imgsz=max(roi_imgsz,640)
        points=[(float(px+x),float(py+y),c) for px,py,c in self._predict(frame[y:y2,x:x2],roi_imgsz)]
        self._frame_sizes=[(px+x,py+y,r) for px,py,r in getattr(self,'_last_sizes',[])]
        return self._filter_static(frame,points)

    def buffered_frame(self,frame,tracker,force_full=False,corners=None):
        """ROI first, periodic global reacquisition, at most two YOLO calls.

        The far search is court-aligned and keeps original source pixels.
        A global pass remains available for high lobs, near-side and OUT balls.
        """
        import numpy as np
        from .far_court_search import far_court_roi,in_far_roi
        h,w=frame.shape[:2]
        far_roi=far_court_roi(frame.shape,corners) if getattr(self,'buffered_far_roi',True) else None
        far_imgsz=getattr(self,'buffered_far_roi_imgsz',1280)
        from .ball_pixels import BufferedMotionHistory
        if not hasattr(self,'buffered_motion'):self.buffered_motion=BufferedMotionHistory()
        def filter_candidates(points):
            if not getattr(self,'buffered_motion_filter',True):return self._filter_static(frame,points)
            # Do not blacklist a real ball just because it passes through a
            # previously occupied cell/poster/line. Source-pixel change takes
            # precedence over the historic coordinate-only static filter.
            kept=[]
            for p in points:
                changed=self.buffered_motion.changed(frame,p[:2])
                if changed is True:kept.append(p)
                elif changed is None:kept.extend(self._filter_static(frame,[p]))
            return kept
        def finish(points):
            self.buffered_motion.observe(frame)
            return points
        local=[];sizes=[];full=[];extra=[];used_local=False;used_far=False
        centre=None
        if tracker.kf is not None:
            velocity=np.asarray(tracker.kf.s[2:])*getattr(tracker,'current_dt',1.)
            centre=np.asarray(tracker.kf.s[:2])+velocity
        far=in_far_roi(centre,far_roi)
        if not force_full and centre is not None and tracker.missed<=4:
            critical=tracker.missed>0 or velocity[1]>max(.7,np.linalg.norm(velocity)*.12)
            radius=min(240.,max(76.,66.+1.7*np.linalg.norm(velocity)+18*tracker.missed))
            lo=np.maximum(0,np.floor(centre-radius).astype(int))
            hi=np.minimum([w,h],np.ceil(centre+radius).astype(int))
            if np.all(hi-lo>=24):
                used_local=True
                size=far_imgsz if far else 768 if critical else 640
                local=[(float(x+lo[0]),float(y+lo[1]),c) for x,y,c in self._predict(frame[lo[1]:hi[1],lo[0]:hi[0]],size)]
                sizes=[(x+lo[0],y+lo[1],r) for x,y,r in self._last_sizes]
                gate=max(20.,min(radius,tracker.gate_px+np.linalg.norm(velocity)))
                supported=sorted((p for p in filter_candidates(local) if p[2]>=max(.06 if far else .12,self.conf) and np.linalg.norm(np.asarray(p[:2])-centre)<=min(gate,max(12.,2.5*np.linalg.norm(velocity)+8) if far else gate)),key=lambda p:p[2],reverse=True)
                if supported and (len(supported)==1 or supported[0][2]-supported[1][2]>=.12):
                    self._frame_sizes=sizes
                    self.live_ball_path='far_measured_crop' if far else 'measured_crop'
                    self.last_detection_stats=dict(full_candidates=0,tile_candidates=0,tiled=False,raw_candidates=len(local),filtered_candidates=len(supported),removed_static=0,far_roi=far,far_roi_candidates=len(supported) if far else 0)
                    return finish(supported)
        # Following a miss at the distant end, use the second pass on the
        # entire high-resolution far search window instead of downsampling
        # back to the full image. Periodic full scans still cover other zones.
        if used_local and far and far_roi is not None and tracker.missed%2==0:
            x,y,x2,y2=far_roi
            extra=[(float(px+x),float(py+y),c) for px,py,c in self._predict(frame[y:y2,x:x2],far_imgsz)]
            sizes.extend((px+x,py+y,r) for px,py,r in self._last_sizes)
            used_far=True
        else:
            full=(self._predict(frame,self.imgsz) if getattr(self,'buffered_motion_filter',True)
                  else self._global_candidates(frame))
            sizes.extend(self._last_sizes)
        # Keep the two-call budget. When acquisition is lost, scan the
        # distant court in consecutive triples, even if a global distractor
        # has high confidence. Every fourth search still explores other tiles.
        if not used_local and self.tiles_enabled:
            step=getattr(self,'_buffered_tile_step',0)
            self._buffered_tile_step=step+1
            weak=max((p[2] for p in full),default=0.)<self.tile_trigger_conf
            searching=centre is None or tracker.missed>0
            if far_roi is not None and (far or (searching and step%4!=3)):
                x,y,x2,y2=far_roi
                extra=[(float(px+x),float(py+y),c) for px,py,c in self._predict(frame[y:y2,x:x2],far_imgsz)]
                sizes.extend((px+x,py+y,r) for px,py,r in self._last_sizes)
                used_far=True
            elif weak:
                tw=min(w,max(32,round(w*(.5+self.tile_overlap/2))))
                th=min(h,max(32,round(h*(.5+self.tile_overlap/2))))
                if tw<w or th<h:
                    order=((0,0),(w-tw,0),(0,h-th),(w-tw,0),(0,0),(w-tw,h-th))
                    x,y=order[step%len(order)]
                    extra=[(float(px+x),float(py+y),c) for px,py,c in self._predict(frame[y:y+th,x:x+tw],self.tile_imgsz)]
                    sizes.extend((px+x,py+y,r) for px,py,r in self._last_sizes)
        self._frame_sizes=sizes
        raw=self._deduplicate(local+full+extra)
        points=filter_candidates(raw)
        self.live_ball_path='far_search' if used_far else 'full_frame'
        self.last_detection_stats=dict(full_candidates=len(full),tile_candidates=len(extra),tiled=bool(extra),raw_candidates=len(raw),filtered_candidates=len(points),removed_static=len(raw)-len(points),far_roi=used_far or (used_local and far),far_roi_candidates=len(extra) if used_far else len(local) if used_local and far else 0)
        return finish(points)

    def realtime_frame(self, frame, tracker, force_full=False):
        """Bound live search to at most two model calls; keep original pixel coordinates."""
        import numpy as np
        h,w=frame.shape[:2]
        tried_crop=False
        if not force_full and tracker.kf is not None and tracker.missed<=2:
            velocity=np.asarray(tracker.kf.s[2:])*getattr(tracker,'current_dt',1.)
            centre=np.asarray(tracker.kf.s[:2])+velocity
            radius=min(240.,max(80.,72.+1.5*np.linalg.norm(velocity)))
            lo=np.maximum(0,np.floor(centre-radius).astype(int))
            hi=np.minimum([w,h],np.ceil(centre+radius).astype(int))
            if np.all(hi-lo>=24):
                tried_crop=True
                points=[(float(x+lo[0]),float(y+lo[1]),c) for x,y,c in self._predict(frame[lo[1]:hi[1],lo[0]:hi[0]],512)]
                points=self._filter_static(frame,points)
                sizes=[(x+lo[0],y+lo[1],r) for x,y,r in getattr(self,'_last_sizes',[])]
                gate=max(20.,min(radius,tracker.gate_px+np.linalg.norm(velocity)))
                strong=sorted((p for p in points if p[2]>=max(.30,self.conf) and np.linalg.norm(np.asarray(p[:2])-centre)<=gate),key=lambda p:p[2],reverse=True)
                if strong and (len(strong)==1 or strong[0][2]-strong[1][2]>=.12):
                    self._frame_sizes=sizes;self.live_ball_path='measured_crop';return strong
        self.live_ball_path='full_frame'
        full=self._global_candidates(frame)
        self._frame_sizes=list(getattr(self,'_last_sizes',[]))
        extra=[]
        # A missed ball can be tiny at the far baseline. Rotate one tile per
        # weak frame (upper half twice as often), never four extra GPU calls.
        if not tried_crop and self.tiles_enabled and max((p[2] for p in full),default=0.)<self.tile_trigger_conf:
            tw=min(w,max(32,round(w*(.5+self.tile_overlap/2))))
            th=min(h,max(32,round(h*(.5+self.tile_overlap/2))))
            if tw<w or th<h:
                step=getattr(self,'_realtime_tile_step',0);self._realtime_tile_step=step+1
                order=((0,0),(w-tw,0),(0,h-th),(w-tw,0),(0,0),(w-tw,h-th))
                x,y=order[step%len(order)]
                extra=[(float(px+x),float(py+y),c) for px,py,c in self._predict(frame[y:y+th,x:x+tw],self.tile_imgsz)]
                self._frame_sizes.extend((px+x,py+y,r) for px,py,r in getattr(self,'_last_sizes',[]))
        return self._filter_static(frame,self._deduplicate(full+extra))

    def recover(self, frame, tracker, detections):
        """Rescan a bounded local region only when the main pass loses the ball."""
        import numpy as np
        if tracker.kf is None or tracker.missed > 3:
            if detections:
                return []
            return [] if getattr(self,'model_roi_only',False) else self._recover_motion(frame)
        position = np.asarray(tracker.kf.s[:2])
        velocity = np.asarray(tracker.kf.s[2:])*getattr(tracker,'current_dt',1.)
        predicted = position+velocity
        gate = tracker.gate_px+2*np.linalg.norm(velocity)
        if any(d[2]>=max(.45,getattr(self,'conf',.05)) and np.linalg.norm(np.array(d[:2])-predicted) <= gate for d in detections):
            return []
        center = position+.5*velocity
        radius = min(240.,max(64.,80.+1.25*np.linalg.norm(velocity)))
        height,width = frame.shape[:2]
        lo=np.maximum(0,np.floor(center-radius).astype(int))
        hi=np.minimum([width,height],np.ceil(center+radius).astype(int))
        if np.any(hi-lo < 16):return []
        crop=frame[lo[1]:hi[1],lo[0]:hi[0]]
        found=self._predict(crop,512)
        self._frame_sizes=getattr(self,'_frame_sizes',[])+[(x+lo[0],y+lo[1],r) for x,y,r in getattr(self,'_last_sizes',[])]
        return self._filter_static(frame, [(float(x+lo[0]),float(y+lo[1]),conf)
                for x,y,conf in found if conf>=max(.15,getattr(self,'conf',.05))])

    def _recover_motion(self, frame):
        """Keep established recovery, then try small green/white proposals."""
        import cv2
        import numpy as np
        background = getattr(self,'background',None)
        if background is None or background.shape != frame.shape:return []
        height,width=frame.shape[:2]
        expected_area=max(4.,(max(height,width)/450.)**2)
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        changed=np.max(np.abs(frame.astype(np.int16)-background.astype(np.int16)),axis=2)>25
        def proposals(mask):
            mask=(mask.astype(bool)&changed).astype(np.uint8)
            count,_,stats,centers=cv2.connectedComponentsWithStats(mask);out=[]
            for i in range(1,count):
                x,y,w,h,area=stats[i]
                if not (3<=area<=800 and 2<=min(w,h) and max(w,h)<=65 and max(w,h)/min(w,h)<10):continue
                point=centers[i]
                if self._filter_static(frame,[(float(point[0]),float(point[1]),1.)]):out.append((int(area),point))
            return out
        def confirm(regions):
            found=[]
            for _,center in regions:
                lo=np.maximum(0,np.floor(center-48).astype(int));hi=np.minimum([width,height],np.ceil(center+48).astype(int))
                crop=frame[lo[1]:hi[1],lo[0]:hi[0]]
                for x,y,conf in self._predict(crop,512):
                    point=np.array([x+lo[0],y+lo[1]])
                    if np.linalg.norm(point-center)<=25:found.append((float(point[0]),float(point[1]),conf))
            return self._filter_static(frame,found)
        # Original masks/order/results remain unchanged whenever they work.
        yellow=proposals(cv2.inRange(hsv,(18,65,150),(45,255,255)))
        original=sorted(yellow,key=lambda p:p[0],reverse=True)[:3]
        found=confirm(original)
        if found:return found
        # Separate masks keep green court paint from swallowing yellow balls.
        green=proposals(cv2.inRange(hsv,(45,35,140),(85,255,255)))
        white=cv2.inRange(hsv,(0,0,205),(179,65,255))
        _,labels,stats,_=cv2.connectedComponentsWithStats(white)
        eligible=stats[:,4]<=max(12,expected_area*4);eligible[0]=False
        white=eligible[labels].astype(np.uint8)*255
        extra=[]
        for proposal in sorted(yellow+green+proposals(white),key=lambda p:abs(np.log(max(1,p[0])/expected_area))):
            if any(np.linalg.norm(proposal[1]-p[1])<1 for p in original+extra):continue
            extra.append(proposal)
            if len(extra)==3:break
        return confirm(extra)


class PoseTracker:
    """Player detections with persistent IDs and short optical-flow recovery."""

    def __init__(self, model_path="yolo11n-pose.pt", imgsz=960, conf=0.4,
                 device=None, min_box_h=12, view="side", player_conf=0.15,
                 player_new_conf=0.3, max_missed=30, topdown_tiles=True,
                 background_recovery=False, top_player_model='models/player_top_best.pt',
                 top_imgsz=640, player_count=4, hold_missed=2,
                 person_model="yolo11m.pt", person_imgsz=960):
        from .model_pool import load_yolo
        from .config import ROOT
        from .tracker import PlayerTracker

        # Broad COCO person training is the primary detector for unseen videos.
        # The local top checkpoint supplements missed people; it cannot replace
        # the general detector merely because the file exists.
        self.det_model = load_yolo(str(ROOT / person_model))
        self.det_classes = _classes(self.det_model, 'person', [0])
        specialist = ROOT / top_player_model
        self.top_specialist = view == 'topdown' and specialist.exists()
        self.specialist_model = load_yolo(str(specialist)) if self.top_specialist else None
        self.pose_model = load_yolo(model_path) if view != 'topdown' else None
        self.person_imgsz = person_imgsz
        self.player_count = player_count
        self.scene = None
        self._scene_initialized = False
        self.note = f"general person: {person_model}" + (f" + supplement: {specialist.name}" if self.top_specialist else "")
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self.min_box_h, self.view, self.player_conf = min_box_h, view, player_conf
        self.topdown_tiles = topdown_tiles
        self.top_imgsz = top_imgsz
        self.background_recovery = background_recovery
        self.foreground = None
        self.half = _use_half(device)
        self.tracker = PlayerTracker(max_missed=max_missed, new_track_conf=player_new_conf,
                                     max_players=player_count if view == 'topdown' else None,
                                     hold_missed=max(hold_missed, 8) if view == 'side' else hold_missed)

    @staticmethod
    def _nms(people, threshold=0.45):
        """Merge repeated detections from different orientations/models."""
        kept = []
        for person in sorted(people, key=lambda p: p["conf"], reverse=True):
            a = person["bbox"]
            duplicate = False
            for other in kept:
                b = other["bbox"]
                intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
                area_a = (a[2] - a[0]) * (a[3] - a[1])
                area_b = (b[2] - b[0]) * (b[3] - b[1])
                union = area_a + area_b - intersection
                nested = intersection / max(1, min(area_a, area_b)) > .85
                if intersection / max(union, 1) > threshold or nested:
                    # Preserve measured anatomy from the pose model when the
                    # generic detector supplied the better body box.
                    old = sum(k[2] for k in other.get('kpts', []))
                    new = sum(k[2] for k in person.get('kpts', []))
                    if new > old:
                        other['kpts'] = person['kpts']
                    duplicate = True
                    break
            if not duplicate:
                kept.append(person)
        return kept

    @staticmethod
    def _merge_views(primary, additional):
        """Alternate views fill missing people, not extra boxes on their shadows."""
        merged = list(primary)
        for person in sorted(additional, key=lambda p: p['conf'], reverse=True):
            a = person['bbox']
            duplicate = False
            for known in merged:
                b = known['bbox']
                intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
                smaller = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
                if intersection / max(1, smaller) > .15:
                    known['conf'] = max(known['conf'], person['conf'])
                    duplicate = True
                    break
            if not duplicate:
                merged.append(person)
        return merged

    def _predict_views(self, model, frame, size, classes, turns=(0,)):
        import numpy as np

        height, width = frame.shape[:2]
        kw = dict(imgsz=size, conf=self.player_conf, classes=classes, verbose=False)
        if self.half:
            kw['half'] = True
        if self.device:
            kw['device'] = self.device
        people = []
        for turn in turns:
            source = np.ascontiguousarray(np.rot90(frame, turn)) if turn else frame
            result = model.predict(source, **kw)[0]
            boxes=result.boxes
            if hasattr(boxes,'xyxy') and hasattr(boxes.xyxy,'cpu'):
                rows=zip(boxes.xyxy.cpu().tolist(),boxes.conf.cpu().tolist())
            else:
                rows=((box.xyxy[0].tolist(),float(box.conf[0])) for box in boxes)
            for (x1,y1,x2,y2),confidence in rows:
                if turn == 1:
                    coords = [width-y2, x1, width-y1, x2]
                elif turn == 2:
                    coords = [width-x2, height-y2, width-x1, height-y1]
                elif turn == 3:
                    coords = [y1, height-x2, y2, height-x1]
                else:
                    coords = [x1, y1, x2, y2]
                if min(coords[2]-coords[0], coords[3]-coords[1]) >= self.min_box_h:
                    people.append({'bbox': coords, 'conf': float(confidence),
                                   'kpts': [[0., 0., 0.] for _ in range(17)]})
        return people

    def _scene_filter(self, people):
        scene = getattr(self, 'scene', None)
        if getattr(self, 'view', None) == 'side' and scene is None:
            # A person is not necessarily a player. Wait for court evidence
            # before creating roles; known players may still be associated.
            for person in people:
                person['player_candidate'] = False
            return people
        kept = []
        tracks = getattr(self.tracker, 'tracks', {})
        reference_areas = sorted((t['person']['bbox'][2]-t['person']['bbox'][0]) *
                                 (t['person']['bbox'][3]-t['person']['bbox'][1]) for t in tracks.values())
        if not reference_areas:
            reference_areas = sorted((p['bbox'][2]-p['bbox'][0]) * (p['bbox'][3]-p['bbox'][1])
                                     for p in people if p.get('conf', 0) >= .3)
        reference_area = reference_areas[len(reference_areas)//2] if reference_areas else 0
        appearance = getattr(self, '_appearance', None)
        floor_like = [appearance.is_shadow(p['bbox']) if appearance is not None else False for p in people]
        anchored = []
        for person in people:
            a, b, c, d = person['bbox']
            anchored.append(any(
                (((a+c)/2-(t['person']['bbox'][0]+t['person']['bbox'][2])/2)**2 +
                 ((b+d)/2-(t['person']['bbox'][1]+t['person']['bbox'][3])/2)**2)**.5 < max(c-a, d-b)*.35
                for t in tracks.values()))
        for index, person in enumerate(people):
            person.pop('_rejected_reason', None)
            box = person['bbox']
            if getattr(self, 'view', None) == 'topdown' and reference_area:
                x1, y1, x2, y2 = box
                area = (x2-x1)*(y2-y1)
                ball_inside = any(conf >= .35 and x1 <= x <= x2 and y1 <= y <= y2
                                  for x, y, conf in getattr(self, '_ball_detections', []))
                suspicious_size = area < reference_area*.15 or (
                    area < reference_area*.4 and floor_like[index] and not anchored[index])
                if ball_inside and suspicious_size:
                    person['_rejected_reason'] = 'ball_not_person'
                    continue
            if floor_like[index]:
                shadow_duplicate = False
                for other_index, other in enumerate(people):
                    if other_index == index or floor_like[other_index]:
                        continue
                    a, b, c, d = box
                    x, y, z, w = other['bbox']
                    intersection = max(0, min(c,z)-max(a,x)) * max(0, min(d,w)-max(b,y))
                    smaller = min((c-a)*(d-b), (z-x)*(w-y))
                    aligned = abs((a+c-x-z)/2) < min(c-a,z-x)*.5
                    nearby = abs((b+d-y-w)/2) < max(d-b,w-y)*1.2
                    if anchored[index] and (b+d-y-w)/2 < min(d-b,w-y)*.2:
                        continue
                    if intersection / max(1, smaller) > .1 or (aligned and nearby):
                        shadow_duplicate = True
                        break
                if shadow_duplicate:
                    person['_rejected_reason'] = 'shadow_duplicate'
                    continue
            if getattr(self, 'view', None) == 'topdown' and scene is not None and not scene.plausible_person_size(box):
                person['_rejected_reason'] = 'too_small_for_person'
                continue
            allowed = scene is None or scene.accepts(box)
            if getattr(self, 'view', None) == 'side' and scene is not None:
                if allowed:
                    x, y = scene.position(box)
                    person['court_player'] = -.03 <= x <= 1.03
                    person['player_candidate'] = person['court_player']
                elif scene.accepts(box, margin=.6):
                    # Keep a wide detection for association with an already
                    # known player; it is not eligible to create a new ID.
                    known = tracks.get(person.get('id'))
                    trusted = person.get('court_player') or (known and known.get('court_player'))
                    # Association with an old track does not turn an
                    # off-court detection into a new public player candidate.
                    person['player_candidate'] = False
                    if person.get('id') is None or trusted:
                        person['scene_xy'] = scene.position(box)
                        kept.append(person)
                        continue
                    person['_rejected_reason'] = 'outside_player_region'
                    continue
                else:
                    person['_rejected_reason'] = 'outside_player_region'
                    continue
            if not allowed and scene.accepts(box, margin=.6):
                cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
                for track in tracks.values():
                    if getattr(self, 'view', None) == 'side' and not track['person'].get('court_player'):
                        continue
                    a, b, c, d = track['person']['bbox']
                    if ((cx-(a+c)/2)**2 + (cy-(b+d)/2)**2)**.5 < max(c-a, d-b)*1.5:
                        allowed = True
                        if getattr(self, 'view', None) == 'side':
                            person['court_player'] = True
                        break
            if allowed:
                if scene is not None:
                    person['scene_xy'] = scene.position(box)
                kept.append(person)
            else:
                person['_rejected_reason'] = 'outside_player_region'
        return kept

    def prepare_frame(self, frame):
        if self.view == 'topdown':
            from .player_scene import PlayerAppearance
            self._appearance = PlayerAppearance(frame)
        self._scene_calls = getattr(self, '_scene_calls', 0) + 1
        if getattr(self,'_live_external_scene',False):return
        refresh = self._scene_calls % 15 == 0
        if not getattr(self, '_scene_initialized', True) or getattr(self, 'scene', None) is None or refresh:
            from .player_scene import PlayerScene, SidePlayerScene
            scene_type = PlayerScene if self.view == 'topdown' else SidePlayerScene
            candidate = scene_type.from_frame(frame)
            if self.view=='topdown':
                from .court_detection import detect_top_court
                detected=detect_top_court(frame)
                if detected is not None:candidate=PlayerScene(detected.corners)
            if candidate is not None or getattr(self, 'scene', None) is None:
                self.scene = candidate
            self._scene_initialized = True

    def prepare_video(self, video, start_frame=0, max_frames=0):
        if self.view == 'side':
            from .player_scene import SidePlayerScene
            scene = SidePlayerScene.from_video(video, start_frame=start_frame, max_frames=max_frames)
            if scene is not None:
                self.scene, self._scene_initialized = scene, True

    def detect(self, frame):
        self.prepare_frame(frame)
        turns = range(4) if self.view == 'topdown' else (0,)
        size = getattr(self, 'person_imgsz', max(self.imgsz, 1280))
        if self.view == 'side' and getattr(self.det_model, 'kind', None) == 'pose' and getattr(self.pose_model, 'kind', None) == 'pose':
            return self._nms(self._scene_filter(self._pose_people(frame)))
        people = self._predict_views(self.det_model, frame, size, self.det_classes)
        people = self._nms(self._scene_filter(people))
        target = getattr(self, 'player_count', 4)
        def enough():
            return sum(p['conf'] >= getattr(self.tracker, 'new_track_conf', .3) for p in people) >= target
        if self.view == 'topdown':
            for turn in (1, 2, 3):
                if enough():
                    break
                extra = self._predict_views(self.det_model, frame, size, self.det_classes, (turn,))
                people = self._merge_views(people, self._scene_filter(extra))
        if not enough() and getattr(self, 'specialist_model', None) is not None:
            extra = self._predict_views(self.specialist_model, frame, self.top_imgsz, None, turns)
            people = self._merge_views(people, self._nms(self._scene_filter(extra)))
        if self.view == 'topdown' and self.topdown_tiles and not enough():
            height = frame.shape[0]
            for start, end in ((0, int(height*.6)), (int(height*.4), height)):
                extra = self._predict_views(self.det_model, frame[start:end], size, self.det_classes, turns)
                for person in extra:
                    person['bbox'][1] += start
                    person['bbox'][3] += start
                people = self._merge_views(people, self._nms(self._scene_filter(extra)))
                if enough():
                    break
        people.extend(self._pose_people(frame))
        if not enough():
            people = self.recover(frame, people)
        return self._nms(self._scene_filter(people))

    def _pose_people(self,frame):
        people=[]
        if self.pose_model is None:return people
        kw=dict(imgsz=self.imgsz,conf=self.conf,verbose=False)
        if self.half:kw['half']=True
        if self.device:kw['device']=self.device
        result=self.pose_model.predict(frame,**kw)[0]
        if result.keypoints is not None:
            # Transfer once, rather than synchronizing CUDA separately for
            # every spectator's box and keypoints in a broadcast frame.
            boxes=result.boxes.xyxy.cpu().tolist()
            scores=result.boxes.conf.cpu().tolist()
            poses=result.keypoints.data.cpu().tolist()
            for coords,score,kpts in zip(boxes,scores,poses):
                if coords[3]-coords[1]>=self.min_box_h:
                    people.append(dict(bbox=coords,conf=float(score),kpts=kpts))
        return people

    def realtime_frame(self,frame,ball_detections=None):
        """Single pose pass between periodic full player refreshes."""
        self._ball_detections=ball_detections or []
        self.tracker.skip_flow_when_observed=True
        self.prepare_frame(frame)
        people=self._nms(self._scene_filter(self._pose_people(frame)))
        self.live_person_path='pose_light'
        return self.track(frame,people)

    def stream_frame(self,frame,ball_detections=None):
        """Avoid a redundant Side person model only after pose finds all players.

        Missing people trigger broad COCO recovery. Overhead recovery is
        incremental so one image cannot block all subsequent observations.
        """
        import numpy as np
        self.tracker.skip_flow_when_observed=True
        if self.view!='side':
            self._ball_detections=ball_detections or []
            self.prepare_frame(frame)
            target=getattr(self,'player_count',4)
            raw=self._predict_views(self.specialist_model,frame,self.top_imgsz,None) if self.specialist_model is not None else []
            people=self._nms(self._scene_filter(raw))
            def supported(p):
                if p['conf']>=self.tracker.new_track_conf:return True
                box=p['bbox'];center=np.asarray([(box[0]+box[2])/2,(box[1]+box[3])/2])
                return p['conf']>=self.player_conf and any(
                    np.linalg.norm(center-(np.asarray(t['person']['bbox'][:2])+t['person']['bbox'][2:])/2)<max(box[2]-box[0],box[3]-box[1])*.75
                    for t in self.tracker.tracks.values())
            if self.scene is not None and sum(supported(p) for p in people)>=target:
                self.live_person_path='top_specialist_all_players'
                return self.track(frame,people)
            # Keep broad person recognition for unseen videos. Distribute the
            # rotated/tiled recovery across successive CURRENT frames instead
            # of spending seconds on every orientation of a single old image.
            extra=self._predict_views(self.det_model,frame,self.person_imgsz,self.det_classes)
            people=self._merge_views(people,self._scene_filter(extra))
            if sum(supported(p) for p in people)<target:
                step=getattr(self,'_live_recovery_step',0);self._live_recovery_step=step+1
                turn=1+step%3
                extra=self._predict_views(self.det_model,frame,self.person_imgsz,self.det_classes,(turn,))
                people=self._merge_views(people,self._scene_filter(extra))
                if self.topdown_tiles and step%3==2:
                    h=frame.shape[0];start=0 if (step//3)%2==0 else int(h*.4)
                    stop=int(h*.6) if start==0 else h
                    extra=self._predict_views(self.det_model,frame[start:stop],self.person_imgsz,self.det_classes)
                    for p in extra:p['bbox'][1]+=start;p['bbox'][3]+=start
                    people=self._merge_views(people,self._scene_filter(extra))
            self.live_person_path='general_fallback'
            return self.track(frame,self._nms(self._scene_filter(people)))
        self._ball_detections=ball_detections or []
        self.prepare_frame(frame)
        raw_pose=self._pose_people(frame)
        people=self._nms(self._scene_filter([dict(p) for p in raw_pose]))
        target=getattr(self,'player_count',4)
        enough=getattr(self,'scene',None) is not None and sum(p['conf']>=getattr(self.tracker,'new_track_conf',.3) and p.get('player_candidate',True) for p in people)>=target
        if enough:
            # Tracking/role checks can reject a pose box after initial NMS.
            # Only skip the broad detector when all players survive those
            # checks; otherwise restore association before the full fallback.
            import copy
            saved=(copy.deepcopy(self.tracker.tracks),self.tracker.previous_gray,self.tracker.next_id)
            tracked=self.track(frame,people)
            if sum(p.get('state','det')=='det' for p in tracked)>=target:
                self.live_person_path='pose_all_players'
                return tracked
            self.tracker.tracks,self.tracker.previous_gray,self.tracker.next_id=saved
        self.live_person_path='general_fallback'
        if getattr(self.det_model, 'kind', None) == getattr(self.pose_model, 'kind', None) == 'pose':
            return self.track(frame, people)
        extra=self._predict_views(self.det_model,frame,self.person_imgsz,self.det_classes)
        base=self._nms(self._scene_filter(extra))
        people=self._nms(self._scene_filter(base+raw_pose))
        if len(people)<target:people=self.recover(frame,people)
        return self.track(frame,people)

    def recover(self, frame, people):
        """Confirm uncovered foreground proposals at a more useful object scale."""
        import numpy as np

        if self.foreground is None:
            return people
        height, width = frame.shape[:2]
        for proposal in self.foreground.boxes(frame):
            x1, y1, x2, y2 = proposal
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            # Do not repeatedly infer regions already explained by a detection.
            if any(p['bbox'][0] <= cx <= p['bbox'][2] and
                   p['bbox'][1] <= cy <= p['bbox'][3] for p in people):
                continue
            pad = max(x2 - x1, y2 - y1) * .5
            left, top = max(0, int(x1 - pad)), max(0, int(y1 - pad))
            right, bottom = min(width, int(x2 + pad)), min(height, int(y2 + pad))
            crop = frame[top:bottom, left:right]
            ch, cw = crop.shape[:2]
            if min(ch, cw) < 12:
                continue
            candidates = []
            for turn in range(4):
                source = np.ascontiguousarray(np.rot90(crop, turn))
                kw = dict(imgsz=320, conf=self.player_conf, classes=self.det_classes,
                          verbose=False)
                if self.half:
                    kw['half'] = True
                if self.device:
                    kw['device'] = self.device
                result = self.det_model.predict(source, **kw)[0]
                for box in result.boxes:
                    a, b, c, d = box.xyxy[0].tolist()
                    if turn == 1:
                        coords = [cw - d, a, cw - b, c]
                    elif turn == 2:
                        coords = [cw - c, ch - d, cw - a, ch - b]
                    elif turn == 3:
                        coords = [b, ch - c, d, ch - a]
                    else:
                        coords = [a, b, c, d]
                    coords = [coords[0] + left, coords[1] + top,
                              coords[2] + left, coords[3] + top]
                    # Require overlap with the foreground rather than a bystander in the crop.
                    ix = max(0, min(coords[2], x2) - max(coords[0], x1))
                    iy = max(0, min(coords[3], y2) - max(coords[1], y1))
                    if ix * iy < .3 * (x2 - x1) * (y2 - y1):
                        continue
                    candidates.append({'bbox': coords, 'conf': float(box.conf[0]),
                                       'source': 'foreground_verified',
                                       'kpts': [[0., 0., 0.] for _ in range(17)]})
            people.extend(self._nms(candidates))
        return self._nms(people)

    def __call__(self, frame, ball_detections=None):
        self._ball_detections = ball_detections or []
        return self.track(frame, self.detect(frame))

    def track(self, frame, detections):
        """Apply identical association and role checks in API and diagnostic replay."""
        if (getattr(self, 'aux_pose', False) and self.view == 'side'
                and getattr(self.pose_model, 'kind', None) != 'pose'
                and len(detections) < self.player_count and self.scene is not None):
            # Limit retries when players remain outside the image.
            self._aux_tick = getattr(self, '_aux_tick', -1) + 1
            if self._aux_tick % 3 == 0:
                from .aicheckvar import people as pose_candidates
                extra = self._scene_filter(pose_candidates(frame))
                detections = self._merge_views(detections, extra)
        people = self.tracker.update(frame, detections)
        kept = self._scene_filter(people)
        for person in people:
            if person.get('_rejected_reason'):
                self.tracker.tracks.pop(person['id'], None)
        people = kept
        for person in people:
            record = self.tracker.tracks.get(person['id'])
            if record is not None and person.get('court_player'):
                record['court_player'] = True
        if getattr(self, 'scene', None) is not None:
            for person in people:
                person['scene_xy'] = self.scene.position(person['bbox'])
        return people
