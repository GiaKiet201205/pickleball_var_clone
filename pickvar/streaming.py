"""Stateful inference on received frames. No video reader, pre-pass or file job."""
from collections import Counter,deque
import copy
import json
import math
import struct
import time
import cv2
import numpy as np
from .config import resolve
from .camera_view import camera_from_frame
from .detectors import BallDetector,PoseTracker
from .tracker import BallTracker
from .near_court import NearCourtTracker
from .fixed_court import FixedCourtLock
from .primary_view import PrimaryViewGate
from .court import COURT_W,COURT_L


MAX_PACKET=12*1024*1024


def anchored_pixel_samples(samples,before,after):
    """Keep image observations only between two agreeing model measurements."""
    if not before or not after or before.get('state')!='det' or after.get('state')!='det' or before['seg']!=after['seg']:return []
    if not isinstance(samples,list) or not 3<=len(samples)<=24:return []
    try:points=np.asarray(samples,float)
    except (TypeError,ValueError):return []
    if points.shape!=(len(samples),3) or not np.isfinite(points).all():return []
    times=points[:,0]
    if np.any(np.diff(times)<=0) or max(np.diff(times))>.075 or np.max(np.linalg.norm(np.diff(points[:,1:],axis=0),axis=1))>300:return []
    travel=float(np.linalg.norm(np.diff(points[:,1:],axis=0),axis=1).sum())
    if travel>3*max(18.,float(np.linalg.norm(points[-1,1:]-points[0,1:]))):return []
    start,end=before['t'],after['t']
    if not 0<end-start<=.35:return []
    a=int(np.argmin(abs(times-start)));b=int(np.argmin(abs(times-end)))
    if a>=b or abs(times[a]-start)>.022 or abs(times[b]-end)>.022:return []
    if np.linalg.norm(points[a,1:]-[before['x'],before['y']])>18 or np.linalg.norm(points[b,1:]-[after['x'],after['y']])>18:return []
    return [dict(f=before['f']+(t-start)/(end-start)*(after['f']-before['f']),t=float(t),x=float(x),y=float(y),
                 state='det',seg=after['seg'],conf=min(.5,before['conf'],after['conf']),source='anchored_pixels')
            for t,x,y in points[a+1:b] if start<t<end]


def decode_frame_packet(packet):
    if len(packet)<5 or len(packet)>MAX_PACKET:raise ValueError('Khung hình không hợp lệ.')
    length=struct.unpack('<I',packet[:4])[0]
    if not 0<length<=4096 or 4+length>=len(packet):raise ValueError('Header khung hình không hợp lệ.')
    header=json.loads(packet[4:4+length])
    for name in ('time','fps','epoch','sequence'):
        value=header.get(name)
        if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value):raise ValueError('Thiếu timestamp/FPS hợp lệ.')
    if header['time']<0 or not 1<=header['fps']<=240 or header['epoch']<0 or header['sequence']<0:raise ValueError('Timestamp/FPS ngoài phạm vi.')
    frame=cv2.imdecode(np.frombuffer(packet[4+length:],np.uint8),cv2.IMREAD_COLOR)
    if frame is None or frame.shape[0]*frame.shape[1]>4096*2160:raise ValueError('Không đọc được ảnh khung hình.')
    return header,frame


class FrameStreamAnalyzer:
    def __init__(self,cfg,camera,mode,summary_factory,label_assigner,models_factory=None):
        if set(cfg.get("cameras", {})) == {"side"}:
            if camera not in ("side", "auto"):
                raise ValueError("Only the Side camera is supported.")
            camera = "side"
        self.cfg=copy.deepcopy(cfg);self.camera_request=camera;self.camera=None;self.mode=mode
        self.cfg['analyze'].setdefault('player',{})['player_count']=2 if mode=='singles' else 4
        self.summary_factory=summary_factory;self.label_assigner=label_assigner;self.models_factory=models_factory
        self.event_cfg=copy.deepcopy(self.cfg);self.summary=summary_factory();self.models=None;self.identity=None;self.votes=[];self.sample=-1;self.epoch=None
        self.previous_t=None;self.last_full_ball_t=None;self.last_people_t=None;self.last_people_full_t=None;self.last_summary_t=None;self.tracking_fps=None;self.previous_shape=None;self.clock={};self.visual_samples={};self.motion_samples={};self.raw=deque();self.people={};self.projections={};self.spans=[]
        self.labels={};self.tracked=Counter();self.events=[];self.event_cursor=0;self.heat=Counter()
        self.intervals=deque(maxlen=20);self.sample_fps=30.;self.started=time.perf_counter();self.frames_seen=0
        self.max_seen_time=-1.;self.review_until=-1.;self.primary=None;self.near=None;self.fixed_court=None;self.previous_small=None

    def _configure(self,camera):
        self.camera=camera;self.view='topdown' if camera=='top' else 'side'
        acfg=self.cfg['analyze'];device=acfg.get('device') or None
        if self.models_factory:
            self.models=self.models_factory(camera)
        else:
            import torch
            torch.set_num_threads(max(1,int(acfg.get('cpu_threads',4))))
            cv2.setNumThreads(2)
            path=resolve(acfg['ball_model']);side=resolve(acfg.get('side_ball_model','models/ball_side_primary.pt'))
            if camera=='side' and acfg.get('prefer_side_ball_model',False) and side.is_file():path=side
            from .player_identity import PlayerIdentity
            self.identity=PlayerIdentity(self.mode)
            from .model_pool import shared_models
            with shared_models():
                self.models=(BallDetector(path,acfg['ball_imgsz'],acfg['ball_conf'],device,allow_generic=acfg.get('allow_generic_ball_model',False)),
                         PoseTracker(acfg['pose_model'],acfg['pose_imgsz'],acfg['pose_conf'],device,view=self.view,**acfg['player']))
        if not self.models_factory:self.models[0].configure_ball_search(acfg)
        if camera=='side' and acfg.get('ball_side_recovery',False):
            from .side_ball import SideBallRecovery
            self.models[0].side_recovery=SideBallRecovery()
        self.tracker=BallTracker(**acfg['tracker'])
        self.primary=PrimaryViewGate(self.sample_fps,self.view,background_hold=acfg.get('court_background_hold',False)) if camera=='side' and acfg.get('side_primary_view_only',True) else None
        self.near=NearCourtTracker(self.sample_fps,view=self.view,full_court=camera=='top' or acfg.get('side_court_scope','near')=='full',stabilize=acfg.get('side_court_stabilize',False),background_hold=acfg.get('court_background_hold',False))
        if camera=='side' and acfg.get('stream_fixed_court',False):
            self.fixed_court=FixedCourtLock(warmup_s=acfg.get('live_court_warmup_s',20.),
                stable_s=acfg.get('live_court_stable_s',5.),interval_s=acfg.get('stream_court_interval_s',.5),
                min_quality=acfg.get('live_court_min_quality',.72),tolerance=acfg.get('live_court_tolerance',.006),
                guard_s=acfg.get('live_camera_guard_s',4.))
            # The old primary-view gate also detects the court repeatedly.
            # Do not call it when one-time calibration owns geometry.
            self.primary=None

    def _reset_temporal(self):
        if self.identity:self.identity.reset_motion()
        self.visual_samples.clear();self.motion_samples.clear();self.raw.clear();self.people.clear();self.projections.clear();self.spans.clear();self.intervals.clear()
        self.previous_t=None;self.previous_small=None
        if self.fixed_court is not None:self.fixed_court.reset()
        self.last_full_ball_t=None;self.last_people_t=None;self.last_people_full_t=None;self.last_summary_t=None
        if self.models:
            self.tracker.kf=None;self.tracker.last_measurement=None;self.tracker._static.clear();self.tracker._pending=[];self.tracker._pending_frame=None
            pose=self.models[1];pose.tracker.tracks.clear();pose.tracker.previous_gray=None
            self.near.reset_geometry()
            self.near.previous=None
        # Keep committed match totals; future evidence cannot bridge a seek.
        self.summary.provisional_events=[]

    def _public_event(self,event):
        e=dict(event);keys=sorted(self.clock)
        if not keys:return e
        times=[self.clock[k]['time'] for k in keys]
        frames=[self.clock[k]['frame'] for k in keys]
        f=e['frame_exact'];e['sample_index']=f
        e['t']=float(np.interp(f,keys,times));e['frame_exact']=float(np.interp(f,keys,frames));e['frame']=round(e['frame_exact'])
        if 'ground_frame' in e:
            gf=e['ground_frame'];e['ground_time']=float(np.interp(gf,keys,times));e['ground_frame']=round(float(np.interp(gf,keys,frames)))
        return e

    def _remember_events(self,new_events):
        added=[]
        for e in new_events:
            # Rewatching a section does not award its contacts twice.
            if e['t']<=self.review_until:continue
            duplicate=any(old['type']==e['type'] and old.get('player_label')==e.get('player_label') and abs(old['t']-e['t'])<.12 for old in self.events[-20:])
            if not duplicate:self.events.append(e);added.append(e)
        self.events.sort(key=lambda e:e['t'])
        return added


    def process(self,header,frame):
        tick=time.perf_counter();t=float(header['time']);source_fps=float(header['fps']);epoch=header['epoch']
        if self.tracking_fps is None:self.tracking_fps=source_fps
        if epoch==self.epoch and self.previous_t is not None and t<=self.previous_t:
            return dict(type='frame_result',sequence=header['sequence'],epoch=epoch,ignored=True)
        self.sample+=1;f=self.sample;self.frames_seen+=1
        if epoch!=self.epoch or self.previous_shape not in (None,frame.shape):
            if self.epoch is not None:self.review_until=self.max_seen_time
            self._reset_temporal();self.epoch=epoch
        self.previous_shape=frame.shape
        if self.previous_t is not None and t<=self.previous_t:
            return dict(type='frame_result',sequence=header['sequence'],epoch=epoch,ignored=True)
        gap=t-self.previous_t if self.previous_t is not None else None
        if gap is not None:
            self.intervals.append(gap)
            self.sample_fps=min(source_fps,max(5.,1/float(np.median(self.intervals))))
        self.clock[f]=dict(time=t,frame=round(t*source_fps));self.previous_t=t
        self.max_seen_time=max(self.max_seen_time,t)
        if self.camera is None:
            if self.camera_request in ('top','side'):camera=self.camera_request
            else:
                candidate,quality=camera_from_frame(frame)
                if candidate:self.votes.append(candidate)
                camera=candidate if candidate and self.votes[-3:].count(candidate)>=2 else None
            if camera is not None:self._configure(camera)
        small=cv2.cvtColor(cv2.resize(frame,(64,36)),cv2.COLOR_BGR2GRAY).astype(float)
        cut=self.previous_small is not None and np.abs(small-self.previous_small).mean()>20
        self.previous_small=small
        if cut and self.identity:self.identity.reset_motion()
        if cut and self.models:
            self.tracker.kf=None;self.tracker.last_measurement=None;self.tracker._static.clear();self.tracker._pending=[];self.tracker._pending_frame=None
            self.models[1].tracker.tracks.clear();self.models[1].tracker.previous_gray=None
            self.models[1]._scene_initialized=False;self.models[1].scene=None
            self.near.reset_geometry()
            if self.fixed_court is not None:self.fixed_court.reset()
        accepted=self.camera is not None
        fixed_snapshot=None;fixed_changed=False
        if self.fixed_court is not None:
            fixed_snapshot,fixed_changed=self.fixed_court.update(t,frame)
            accepted=fixed_snapshot is not None
            if fixed_changed and not accepted:
                # Camera moved: stop using old court or ball observations.
                cut=True
                if self.identity:self.identity.reset_motion()
                self.tracker.kf=None;self.tracker.last_measurement=None;self.tracker._static.clear();self.tracker._pending=[];self.tracker._pending_frame=None
                self.models[1].tracker.tracks.clear();self.models[1].tracker.previous_gray=None
                self.models[1].scene=None;self.models[1]._scene_initialized=False
                self.raw.clear();self.people.clear();self.projections.clear();self.spans.clear();self.visual_samples.clear();self.motion_samples.clear()
                self.summary.provisional_events=[]
        if self.primary is not None:
            self.primary.fps=self.sample_fps;self.primary.interval=max(1,round(self.sample_fps*(float(self.cfg['analyze'].get('stream_court_interval_s',.25)) if self.near.stabilize else .5)))
            accepted=self.primary.update(f,frame)
            if self.primary.changed:
                self.near.reset_geometry()
                self.tracker.kf=None;self.tracker.last_measurement=None;self.tracker._static.clear();self.tracker._pending=[];self.tracker._pending_frame=None
                self.models[1].tracker.tracks.clear();self.models[1].tracker.previous_gray=None
        # Sparse observations cannot be joined into a fictitious impact.
        sparse=gap is not None and gap>float(self.cfg['analyze'].get('stream_max_observation_gap',.45))
        if sparse and self.models:
            self.tracker.kf=None;self.tracker.last_measurement=None;self.tracker._static.clear();self.tracker._pending=[];self.tracker._pending_frame=None
        acfg=self.cfg['analyze'];realtime=bool(acfg.get('stream_realtime',False))
        point=None;persons=[];current_labels={}
        if accepted:
            detector,pose=self.models[:2]
            if self.fixed_court is not None:
                snapshot=fixed_snapshot
            else:
                self.near.interval=self.primary.interval if self.near.stabilize and self.primary is not None else max(1,round(self.sample_fps*.5))
                if self.primary is not None and self.primary.last_check==f:
                    snapshot,_=self.near.update(f,frame,detected=self.primary.detected)
                else:snapshot,_=self.near.update(f,frame)
            self.projections[f]=snapshot
            if snapshot is not None:
                from .player_scene import PlayerScene,SidePlayerScene
                scene_type=PlayerScene if self.camera=='top' else SidePlayerScene
                if self.fixed_court is None or fixed_changed or pose.scene is None:
                    pose.scene=scene_type(snapshot['corners']);pose._scene_initialized=True
                pose._live_external_scene=True
            else:pose._live_external_scene=False
            self.tracker.set_frame_size(frame.shape[1],frame.shape[0])
            self.tracker.set_court_hint(snapshot.get('corners') if snapshot else None)
            if self.camera=='side' and self.cfg['analyze'].get('ball_side_recovery',False):
                detector.side_recovery.corners=snapshot['corners'] if snapshot else (pose.scene.corners if pose.scene is not None else None)
                detector.side_recovery.people=next(reversed(self.people.values()),[])
                if cut or sparse or self.primary and self.primary.changed:detector.side_recovery.previous=None
            self.tracker.current_dt=max(.01,gap*self.tracking_fps) if gap is not None else 1.
            force_models=cut or sparse or fixed_changed or bool(self.primary and self.primary.changed)
            refresh_ball=force_models or self.last_full_ball_t is None or t-self.last_full_ball_t>=float(acfg.get('stream_full_ball_interval_s',.25)) or self.camera=='side' and self.tracker.kf is None
            bounded=realtime and callable(getattr(type(detector),'realtime_frame',None))
            if bounded:
                dets=detector.realtime_frame(frame,self.tracker,force_full=refresh_ball)
                if detector.live_ball_path=='full_frame':self.last_full_ball_t=t
            elif callable(getattr(type(detector),'stream_frame',None)):
                dets=detector.stream_frame(frame,self.tracker,force_full=refresh_ball)
                if detector.live_ball_path=='full_frame':self.last_full_ball_t=t
            else:dets=detector(frame)
            if not bounded and (acfg.get('ball_local_recovery',True) or acfg.get('ball_model_roi_recovery',False)):dets.extend(detector.recover(frame,self.tracker,dets))
            point=self.tracker.update(t*self.tracking_fps,dets,dt=self.tracker.current_dt)
            if point:
                if point.get('state')=='det' and callable(getattr(type(detector),'radius_at',None)):
                    point['radius_px']=detector.radius_at([point['x'],point['y']])
                point['f']=f;point['t']=t
                if not sparse and not cut:
                    self.raw.extend(anchored_pixel_samples(header.get('ball_pixels'),self.raw[-1] if self.raw else None,point))
                self.raw.append(point)
            if self.cfg['analyze'].get('verify_ground_contacts',True):
                from .ground_contact import ball_shadow,ball_blur_axis
                self.motion_samples[f]=ball_blur_axis(frame,[point['x'],point['y']]) if point and point.get('state')=='det' else None
                self.visual_samples[f]=ball_shadow(frame,[point['x'],point['y']]) if point and point.get('state')=='det' else None
            # Every received frame is current; no whole-video scene preparation.
            if hasattr(pose,'tracker'):
                pose.tracker.max_missed=max(2,round(self.cfg['analyze']['player'].get('max_missed',30)*self.sample_fps/source_fps))
                pose.tracker.prefer_observed_slots=True
            fresh_people=force_models or self.last_people_t is None or t-self.last_people_t>=float(self.cfg['analyze'].get('stream_pose_interval_s',.20))
            if fresh_people:
                full_people=force_models or self.last_people_full_t is None or t-self.last_people_full_t>=1.2
                if realtime and not full_people and self.view=='side' and callable(getattr(type(pose),'realtime_frame',None)):
                    persons=pose.realtime_frame(frame,ball_detections=dets)
                else:
                    persons=pose.stream_frame(frame,ball_detections=dets) if callable(getattr(type(pose),'stream_frame',None)) else pose(frame,ball_detections=dets)
                    self.last_people_full_t=t
                self.last_people_t=t
            else:
                pose.prepare_frame(frame);pose._ball_detections=dets
                persons=pose.track(frame,[])
            if self.identity:persons=self.identity.update(frame,persons,t)
            if persons:self.people[f]=persons
            current_labels=({p['id']:f"P{p['id']}" for p in persons} if self.identity else self.label_assigner(self.people,frame.shape,self.mode,self.labels,{p['id'] for p in persons}))
            self.labels.update(current_labels)
            for p in persons:
                label=current_labels.get(p['id'])
                if label:self.tracked[label]+=1
                xy=p.get('scene_xy')
                if p.get('state','det')=='det' and xy is not None and np.isfinite(xy).all() and 0<=xy[0]<=1 and 0<=xy[1]<=1:
                    self.heat[min(23,int(xy[0]*24)),min(52,int(xy[1]*53))]+=1
            # Scene identity changes at gaps; keep it until the next break.
            if not self.spans or self.spans[-1]['end']!=f-1 or sparse or cut or fixed_changed or (self.primary and self.primary.changed):
                self.spans.append(dict(start=f,end=f,scene_id=f))
            else:self.spans[-1]['end']=f
        else:self.projections[f]=None
        # Three source frames at 30 FPS are a tenth of a second, not three
        # received samples. Keep enough points to fit each floor-flight leg.
        self.event_cfg['analyze']['events']['bounce_win']=max(2,round(self.sample_fps*.10))
        # Keep every observed ball sample, but don't rerun the full rolling
        # event window on every high-rate inference tick.
        if (self.fixed_court is None or accepted) and (not realtime or self.last_summary_t is None or cut or sparse or fixed_changed or (self.primary and self.primary.changed) or t-self.last_summary_t>=.10):
            self.summary.update(self.raw,self.people,f,self.sample_fps,None,self.view if self.camera else 'side',self.event_cfg,self.labels,self.tracked,
                                self.projections,self.spans,mode=self.mode,frame_times={k:v['time'] for k,v in self.clock.items()},visual_samples=self.visual_samples,motion_samples=self.motion_samples)
            self.last_summary_t=t
        new=self.summary.event_log[self.event_cursor:];self.event_cursor=len(self.summary.event_log)
        added=self._remember_events([self._public_event(e) for e in new if e.get('type')=='bounce'])
        preview=[self._public_event(e) for e in getattr(self.summary,'provisional_events',[]) if e.get('type')=='bounce'] if self.fixed_court is None or accepted else []
        preview=[e for e in preview if e['t']>self.review_until and not any(old['type']==e['type'] and old.get('player_label')==e.get('player_label') and abs(old['t']-e['t'])<.12 for old in self.events[-20:])]
        combined=sorted(self.events+preview,key=lambda e:e['t'])
        public_people=[dict(id=current_labels[p['id']],team=('A' if current_labels[p['id']]=='P1' else 'B') if self.mode=='singles' else ('A' if current_labels[p['id']] in ('P1','P2') else 'B'),
                            bbox=p['bbox']) for p in persons if p['id'] in current_labels]
        court_status=(self.fixed_court.status() if self.fixed_court is not None else self.near.status() if self.near else dict(ready=False,message='Đang tìm góc sân trên khung hiện tại.'))
        primary_status=(dict(accepted=accepted or self.fixed_court.preview is not None,scene_id=self.fixed_court.epoch,reason='fixed_court' if accepted else 'calibrating') if self.fixed_court is not None else self.primary.status() if self.primary else None)
        annotation=dict(frame=round(t*source_fps),time=t,fps=source_fps,sample_fps=self.sample_fps,width=frame.shape[1],height=frame.shape[0],
                        transport='frames',frame_index_is_estimated=True,view=self.view if self.camera else None,players=public_people,
                        ball=[point['x'],point['y']] if point and point.get('state') in ('det','pred') else None,
                        court_corners=(self.projections.get(f) or {}).get('corners') or (self.fixed_court.preview if self.fixed_court is not None else None),
                        court_locked=bool(court_status.get('locked')),
                        court_held=bool((self.projections.get(f) or {}).get('geometry_held')),
                        court_background_verified=bool((self.projections.get(f) or {}).get('background_verified')),
                        ball_state=point.get('state') if point else None,ball_seg=point.get('seg') if point else None,
                        ball_radius_px=point.get('radius_px') if point else None,
                        primary_view=primary_status)
        public_summary=[dict(id=label,team=('A' if label=='P1' else 'B') if self.mode=='singles' else ('A' if label in ('P1','P2') else 'B'),
                             hit_count=0,tracked_frames=self.tracked[label]) for label in ('P1','P2')+(() if self.mode=='singles' else ('P3','P4'))]
        # Bound temporal observations independently of video/camera duration.
        _,window=self.summary.limits(self.sample_fps,self.cfg);cut=f-window
        while self.raw and self.raw[0]['f']<cut:self.raw.popleft()
        for collection in (self.people,self.projections,self.clock,self.visual_samples,self.motion_samples):
            for key in list(collection):
                if key<cut:del collection[key]
        self.spans=[s for s in self.spans if s['end']>=cut]
        elapsed=time.perf_counter()-tick
        return dict(type='frame_result',epoch=epoch,sequence=header['sequence'],annotation=annotation,events_delta=added,provisional_events=preview,
                    effective_camera=self.camera,source_time=t,source_fps=source_fps,sample_fps=self.sample_fps,
                    frame_processing_ms=round(elapsed*1000,1),received_fps=round(1/float(np.median(self.intervals)),2) if self.intervals else 0,coverage_limited=sparse or self.sample_fps<source_fps*.6,
                    near_court_status=court_status,
                    snapshot=dict(camera=self.camera,mode=self.mode,meta=dict(width=frame.shape[1],height=frame.shape[0],fps=source_fps,calibrated=False,
                                     near_court_status=court_status,transport='frames'),
                                  summary=dict(duration_seconds=t,total_bounces=sum(e['type']=='bounce' and e.get('ground_contact') in ('confirmed','estimated') for e in combined),players=public_summary),
                                  heatmap=[dict(x=(x+.5)/24,y=(y+.5)/53,count=n) for (x,y),n in self.heat.items()],heatmap_space='normalized_court'))
