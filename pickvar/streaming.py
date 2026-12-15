"""Stateful inference on received frames. No video reader, pre-pass or file job."""
from collections import Counter,deque
from types import SimpleNamespace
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
from .ball_track_v2 import Config as LiveBallConfig, _court_weight_fn
from .live_ball_v2 import LiveBallEngine
from .near_court import NearCourtTracker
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


class _NoPose:
    def __init__(self):
        self.tracker=SimpleNamespace(tracks={},previous_gray=None,max_missed=2)
        self.scene=None;self._scene_initialized=False;self._live_external_scene=False
    def __call__(self,*args,**kwargs):return []
    def configure_ball_search(self,*args):pass
    def prepare_frame(self,*args):pass
    def track(self,*args):return []

class _NoBall:
    def configure_ball_search(self,*args):pass
    def __call__(self,*args,**kwargs):return []


class FrameStreamAnalyzer:
    def __init__(self,cfg,camera,mode,summary_factory,label_assigner,models_factory=None):
        if set(cfg.get("cameras", {})) == {"side"}:
            if camera not in ("side", "auto"):
                raise ValueError("Only the Side camera is supported.")
            camera = "side"
        self.cfg=copy.deepcopy(cfg);self.lane=self.cfg['analyze'].get('stream_lane','all');self.context_scene=None;self.last_refit_t=None;self.camera_request=camera;self.camera=None;self.mode=mode
        self.cfg['analyze'].setdefault('player',{})['player_count']=2 if mode=='singles' else 4
        self.summary_factory=summary_factory;self.label_assigner=label_assigner;self.models_factory=models_factory
        self.event_cfg=copy.deepcopy(self.cfg);self.summary=summary_factory();self.models=None;self.identity=None;self.votes=[];self.sample=-1;self.epoch=None
        self.previous_t=None;self.last_full_ball_t=None;self.last_people_t=None;self.last_people_full_t=None;self.last_summary_t=None;self.tracking_fps=None;self.previous_shape=None;self.clock={};self.visual_samples={};self.motion_samples={};self.raw=deque();self.people={};self.projections={};self.spans=[]
        self.labels={};self.tracked=Counter();self.events=[];self.event_cursor=0;self.heat=Counter()
        self.intervals=deque(maxlen=20);self.sample_fps=30.;self.started=time.perf_counter();self.frames_seen=0
        self.max_seen_time=-1.;self.review_until=-1.;self.primary=None;self.near=None;self.previous_small=None
        self.ball_candidate_frames=0;self.ball_measured_frames=0;self.ball_candidate_count=0;self.court_rejected_frames=0
        self.live_engine=None;self.engine_fps=None;self.engine_base=None;self.engine_segment=0;self.engine_clock={};self.engine_events=[];self.last_global_wall=None;self.last_global_source=None;self.last_global_sample=None;self.global_passes=0;self.roi_passes=0;self.search_passes=0
        self.static_court=None;self.static_check_t=None;self.static_reference=None;self.cached_people=[];self.scene_corners=None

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
            if self.lane!='ball':self.identity=PlayerIdentity(self.mode)
            from .model_pool import shared_models
            with shared_models():
                detector=(BallDetector(path,acfg['ball_imgsz'],acfg['ball_conf'],device,allow_generic=acfg.get('allow_generic_ball_model',False)) if self.lane!='scene' else _NoBall())
                pose=(PoseTracker(acfg['pose_model'],acfg['pose_imgsz'],acfg['pose_conf'],device,view=self.view,**acfg['player']) if self.lane!='ball' else _NoPose())
                self.models=(detector,pose)
        if not self.models_factory:self.models[0].configure_ball_search(acfg)
        if camera=='side' and acfg.get('ball_side_recovery',False):
            from .side_ball import SideBallRecovery
            self.models[0].side_recovery=SideBallRecovery()
        self.tracker=BallTracker(**acfg['tracker'])
        self.primary=PrimaryViewGate(self.sample_fps,self.view,background_hold=acfg.get('court_background_hold',False)) if self.lane!='ball' and camera=='side' and acfg.get('side_primary_view_only',True) else None
        aux = acfg.get('aicheckvar', {})
        if self.primary is not None:
            self.primary.aux_court = aux.get('court', False)
        if not self.models_factory and self.lane != 'ball':
            self.models[1].aux_pose = aux.get('pose', False)
        self.near=NearCourtTracker(self.sample_fps,view=self.view,full_court=camera=='top' or acfg.get('side_court_scope','near')=='full',stabilize=acfg.get('side_court_stabilize',False),background_hold=acfg.get('court_background_hold',False),paint_refine=acfg.get('live_court_refine',False))

    def _reset_live_engine(self, reset_schedule=False):
        self.live_engine=None;self.engine_fps=None;self.engine_base=None;self.engine_segment+=1;self.engine_clock.clear();self.engine_events=[]
        if reset_schedule:self.last_global_wall=None;self.last_global_source=None;self.last_global_sample=None
        self.static_court=None;self.static_check_t=None;self.static_reference=None;self.cached_people=[];self.scene_corners=None

    def _reset_temporal(self):
        self.context_scene=None;self.last_refit_t=None
        if self.identity:self.identity.reset_motion()
        self.visual_samples.clear();self.motion_samples.clear();self.raw.clear();self.people.clear();self.projections.clear();self.spans.clear();self.intervals.clear()
        self.previous_t=None;self.previous_small=None
        self._reset_live_engine(reset_schedule=True)
        self.last_full_ball_t=None;self.last_people_t=None;self.last_people_full_t=None;self.last_summary_t=None
        if self.models:
            if not self.models_factory:
                self.models[0].still = None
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
        packet=header.get('_ball_packet') if self.lane=='scene' else None
        previous_sample=self.sample
        if packet is not None:self.sample=packet['sample']-1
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
        if packet is not None:
            self.sample_fps=packet['sample_fps'];self.clock.update(packet['clock'])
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
        if self.lane=='ball':
            context=header.get('_scene_context') or {}
            if context.get('epoch')!=epoch:context={}
            scene=context.get('scene_id')
            if self.context_scene is not None and scene is not None and scene!=self.context_scene:cut=True
            if scene is not None:self.context_scene=scene
        if cut:self._reset_live_engine()
        if cut and self.identity:self.identity.reset_motion()
        if cut and self.models:
            if not self.models_factory:
                self.models[0].still = None
            self.tracker.kf=None;self.tracker.last_measurement=None;self.tracker._static.clear();self.tracker._pending=[];self.tracker._pending_frame=None
            self.models[1].tracker.tracks.clear();self.models[1].tracker.previous_gray=None
            self.models[1]._scene_initialized=False;self.models[1].scene=None
            self.near.reset_geometry()
        acfg=self.cfg['analyze'];multi=bool(acfg.get('stream_multi_ball',False))
        # A verified stationary reference avoids repeated line fitting. A cheap
        # background verification periodically checks it; loss triggers normal acquisition.
        if multi and self.static_court is not None and self.primary is not None:
            if self.static_check_t is None or t-self.static_check_t>=float(acfg.get('live_static_check_s',1.0)):
                self.static_check_t=t
                check=self.primary.background.verify(frame) if self.primary.background is not None else {}
                if not check.get('verified') or check.get('displacement_px',0.)>2.5:
                    self.static_court=None;self.static_reference=None
                    self.primary.last_check=-10**9
                    if check.get('verified') or check.get('reason')=='camera_moved_too_far':
                        self.near.reset_geometry();self.primary.reference=None;self._reset_live_engine();cut=True

        refit_due=self.static_court is not None and (self.last_refit_t is None or t-self.last_refit_t>=float(acfg.get('live_court_refit_s',.75)))
        if refit_due:self.last_refit_t=t
        accepted=self.camera is not None
        # Display-only cut signal; a temporary paint miss is not a camera cut.
        court_reset=bool(cut)
        if self.primary is not None and self.static_court is not None and not refit_due:
            self.primary.changed=False;self.primary.accepted=True;self.primary.reason='static_camera_hold';self.primary.last_good=f;self.primary.previous=small
        elif self.primary is not None:
            self.primary.fps=self.sample_fps;self.primary.interval=max(1,round(self.sample_fps*(float(self.cfg['analyze'].get('stream_court_interval_s',.25)) if self.near.stabilize else .5)))
            previous_view=self.primary.previous
            if previous_view is not None:
                difference=np.abs(small-previous_view)
                court_reset=court_reset or bool(difference.mean()>12 and np.percentile(difference,90)>40)
            accepted=self.primary.update(f,frame)
            court_reset=court_reset or self.primary.reason=='alternate_view'
            if self.primary.changed:
                self.near.reset_geometry()
                self._reset_live_engine()
                self.tracker.kf=None;self.tracker.last_measurement=None;self.tracker._static.clear();self.tracker._pending=[];self.tracker._pending_frame=None
                self.models[1].tracker.tracks.clear();self.models[1].tracker.previous_gray=None
        # Sparse observations cannot be joined into a fictitious impact.
        sparse=gap is not None and gap>float(self.cfg['analyze'].get('stream_max_observation_gap',.45))
        if sparse and self.models and not multi:
            self.tracker.kf=None;self.tracker.last_measurement=None;self.tracker._static.clear();self.tracker._pending=[];self.tracker._pending_frame=None
        acfg=self.cfg['analyze'];realtime=bool(acfg.get('stream_realtime',False))
        point=None;persons=[];current_labels={}
        # Court validity gates ground calls, not independent ball detection.
        # A temporarily occluded or unrecognized court must not starve YOLO.
        detect_ball=accepted or bool(acfg.get('stream_ball_without_court',False) and self.models)
        if not accepted:self.court_rejected_frames+=1
        if detect_ball:
            detector,pose=self.models[:2]
            self.near.interval=self.primary.interval if self.near.stabilize and self.primary is not None else max(1,round(self.sample_fps*.5))
            if self.lane=='ball':snapshot=context.get('projection') if t-context.get('time',t)<=2. else None
            elif not accepted:snapshot=None
            elif multi and self.static_court is not None and not refit_due:snapshot=self.static_court
            elif self.primary is not None and self.primary.last_check==f:
                snapshot,_=self.near.update(f,frame,detected=self.primary.detected)
            else:snapshot,_=self.near.update(f,frame)
            if multi and accepted and snapshot and not snapshot.get('geometry_held') and self.primary is not None and self.primary.background is not None and self.primary.background.descriptors is not None:
                # Use the existing stabilizer's fresh polygon; verify reference
                # before holding. Do not treat an unverified hold as a valid court.
                if self.primary.background.set_reference(frame,snapshot['corners']):
                    self.static_court=snapshot;self.static_check_t=t
            self.projections[f]=snapshot
            if snapshot is not None:
                from .player_scene import PlayerScene,SidePlayerScene
                scene_type=PlayerScene if self.camera=='top' else SidePlayerScene
                if not multi or self.scene_corners!=snapshot['corners'] or pose.scene is None:
                    pose.scene=scene_type(snapshot['corners']);pose._scene_initialized=True;self.scene_corners=snapshot['corners']
                pose._live_external_scene=True
            else:pose._live_external_scene=False
            self.tracker.set_frame_size(frame.shape[1],frame.shape[0])
            self.tracker.set_court_hint(snapshot.get('corners') if snapshot else None)
            if self.camera=='side' and self.cfg['analyze'].get('ball_side_recovery',False):
                detector.side_recovery.corners=snapshot['corners'] if snapshot else (pose.scene.corners if pose.scene is not None else None)
                detector.side_recovery.people=next(reversed(self.people.values()),[])
                if cut or sparse or self.primary and self.primary.changed:detector.side_recovery.previous=None
            self.tracker.current_dt=max(.01,gap*self.tracking_fps) if gap is not None else 1.
            self.tracker.acquire_max_gap=max(1.,self.tracking_fps*float(acfg.get('stream_max_observation_gap',.45)))
            force_models=cut or (sparse and not multi) or bool(self.primary and self.primary.changed)
            refresh_ball=force_models or self.last_full_ball_t is None or t-self.last_full_ball_t>=float(acfg.get('stream_full_ball_interval_s',.25)) or self.camera=='side' and self.tracker.kf is None
            bounded=realtime and callable(getattr(type(detector),'realtime_frame',None))
            scheduled=multi and callable(getattr(type(detector),'scheduled_live_frame',None))
            if packet is not None:
                dets=packet['detections']
            elif multi:
                if self.live_engine is None:
                    # Source-frame clock stays fixed for the session. Keep the
                    # integer frame indices required by the supplied fitter.
                    self.engine_fps=max(1.,source_fps);self.engine_base=t
                    self.live_engine=LiveBallEngine(LiveBallConfig(fps=self.engine_fps,width=frame.shape[1],min_conf=float(acfg.get('ball_conf',.05)),init_conf=float(acfg.get('ball_conf',.05))),court_poly=snapshot.get('corners') if snapshot else None)
                engine_f=max(0,round((t-self.engine_base)*self.engine_fps))
                if self.live_engine.last_f is not None:engine_f=max(engine_f,self.live_engine.last_f+1)
                engine_gap=engine_f-self.live_engine.last_f if self.live_engine.last_f is not None else 1
                if gap is not None and gap>float(acfg.get('live_track_gap_s',.65)):
                    self.live_engine=LiveBallEngine(self.live_engine.cfg,court_poly=snapshot.get('corners') if snapshot else None)
                    self.engine_segment+=1;self.engine_clock.clear();self.engine_events=[]
                polygon=snapshot.get('corners') if snapshot else self.static_court.get('corners') if self.static_court else None
                base=_court_weight_fn(polygon);self.live_engine.cw=(lambda x,y:1. if base(x,y)>=1. else .10) if polygon is not None else base
                now=time.perf_counter();interval=float(acfg.get('live_full_ball_interval_s',.25))
                main=next((tr for tr in self.live_engine.tracker.tracks if tr.id==self.live_engine.main_id and not tr.dead),None)
                lost=main is None or main.misses>=2
                global_due=(lost and (self.last_global_sample is None or f-self.last_global_sample>=2)) or self.last_global_wall is None or (now-self.last_global_wall>=interval and t-self.last_global_source>=interval and f-self.last_global_sample>=3)
                if scheduled:
                    dets=detector.scheduled_live_frame(frame,self.live_engine,global_due=global_due,corners=polygon,roi_imgsz=int(acfg.get('live_roi_imgsz',512)),frame_gap=engine_gap)
                    if global_due:self.last_global_wall=now;self.last_global_source=t;self.last_global_sample=f;self.global_passes+=1
                    elif detector.live_ball_path=='search_tile':self.search_passes+=1
                    else:self.roi_passes+=1
                else:dets=detector(frame)
            elif bounded:
                dets=detector.realtime_frame(frame,self.tracker,force_full=refresh_ball)
                if detector.live_ball_path=='full_frame':self.last_full_ball_t=t
            elif callable(getattr(type(detector),'stream_frame',None)):
                dets=detector.stream_frame(frame,self.tracker,force_full=refresh_ball)
                if detector.live_ball_path=='full_frame':self.last_full_ball_t=t
            else:dets=detector(frame)
            if packet is None and not multi and not bounded and (acfg.get('ball_local_recovery',True) or acfg.get('ball_model_roi_recovery',False)):dets.extend(detector.recover(frame,self.tracker,dets))
            if (packet is None and scheduled and not dets and not self.models_factory
                    and self.camera == 'side' and acfg.get('aicheckvar', {}).get('live_ball')
                    and main is not None and main.misses <= 2 and engine_gap == 1):
                roi = self.live_engine.predict_roi()
                if roi is not None:
                    dets = detector.rescue_missing(frame, roi, next(reversed(self.people.values()), []))
            self.ball_candidate_count=len(dets);self.ball_candidate_frames+=int(bool(dets))
            if packet is not None:
                point=dict(packet['point']) if packet['point'] else None
                self.engine_events=packet['engine_events'];self.raw=deque(dict(p) for p in packet['raw'])
                self.visual_samples.update(packet.get('visual_samples',{}));self.motion_samples.update(packet.get('motion_samples',{}))
            elif multi:
                self.engine_clock[engine_f]=f
                # Supply only already observed poses; never read a future frame.
                pose_history={k:self.people[v] for k,v in self.engine_clock.items() if v in self.people and engine_f-k<=max(12,round(self.engine_fps*1.6))}
                out=self.live_engine.push(engine_f,dets,players=pose_history)
                point=out['ball']
                # Keep online state bounded for long matches without changing the supplied class.
                tr=self.live_engine.tracker
                tr.tracks=[x for x in tr.tracks if not x.dead and engine_f-x.pts[-1][0]<=max(2,round(self.engine_fps*.65))]
                tr.tracks.sort(key=lambda x:(x.id==self.live_engine.main_id,x.hits>=tr.cfg.confirm_hits,self.live_engine._score(x)),reverse=True)
                tr.tracks=tr.tracks[:16]
                for trk in tr.tracks:trk.pts=trk.pts[-max(32,self.live_engine.score_points):]
                self.live_engine.events=[e for e in self.live_engine.events if engine_f-e['frame_exact']<=self.live_engine.window*3]
                for k in list(self.engine_clock):
                    if engine_f-k>self.live_engine.window*3:self.engine_clock.pop(k)
                keys=sorted(self.engine_clock)
                self.engine_events=[]
                for event in self.live_engine.events:
                    if event['frame_exact']<keys[0] or event['frame_exact']>keys[-1]:continue
                    mapped=float(np.interp(event['frame_exact'],keys,[self.engine_clock[k] for k in keys]))
                    event_time=float(np.interp(mapped,sorted(self.clock),[self.clock[k]['time'] for k in sorted(self.clock)]))
                    self.engine_events.append(dict(event,frame_exact=mapped,frame=round(mapped),t=event_time,engine_status=event['status']))
                if point:point=dict(point,seg=self.engine_segment*100000+point['seg'])
            else:point=self.tracker.update(t*self.tracking_fps,dets,dt=self.tracker.current_dt)
            self.ball_measured_frames+=int(bool(point and point.get('state')=='det'))
            if point:
                if point.get('state')=='det' and callable(getattr(type(detector),'radius_at',None)):
                    point['radius_px']=detector.radius_at([point['x'],point['y']])
                point['f']=f;point['t']=t
                if packet is None and accepted and (not multi or point.get('state')=='det'):
                    if (not multi or self.lane=='ball') and not sparse and not cut and not (self.primary and self.primary.changed):
                        self.raw.extend(anchored_pixel_samples(header.get('ball_pixels'),self.raw[-1] if self.raw else None,point))
                    self.raw.append(point)
            if self.lane=='ball':
                if point and point.get('state')=='det' and acfg.get('verify_ground_contacts',True):
                    from .ground_contact import ball_shadow,ball_blur_axis
                    self.visual_samples[f]=ball_shadow(frame,[point['x'],point['y']])
                    self.motion_samples[f]=ball_blur_axis(frame,[point['x'],point['y']])
                keep_after=t-7.
                while self.raw and self.raw[0]['t']<keep_after:self.raw.popleft()
                self.clock={k:v for k,v in self.clock.items() if v['time']>=keep_after}
                self.visual_samples={k:v for k,v in self.visual_samples.items() if k in self.clock}
                self.motion_samples={k:v for k,v in self.motion_samples.items() if k in self.clock}
                annotation=dict(frame=round(t*source_fps),time=t,fps=source_fps,sample_fps=self.sample_fps,
                    transport='frames',live_v2=multi,ball_independent=True,
                    ball=[point['x'],point['y']] if point else None,
                    ball_state=point.get('state') if point else None,ball_seg=point.get('seg') if point else None,
                    ball_radius_px=point.get('radius_px') if point else None,
                    primary_view=context.get('primary_view'))
                if snapshot is not None:annotation.update(court_corners=snapshot['corners'],court_time=context.get('time'))
                return dict(type='frame_result',lane='ball',epoch=epoch,sequence=header['sequence'],annotation=annotation,
                    source_time=t,source_fps=source_fps,frame_processing_ms=round((time.perf_counter()-tick)*1000,1),
                    received_fps=round(1/float(np.mean(self.intervals)),2) if self.intervals else 0,
                    coverage_limited=sparse or self.sample_fps<source_fps*.6,
                    ball_diagnostics=dict(received_frames=self.frames_seen,candidate_frames=self.ball_candidate_frames,
                        measured_frames=self.ball_measured_frames,candidates=self.ball_candidate_count,
                        global_passes=self.global_passes,roi_passes=self.roi_passes,search_passes=self.search_passes),
                    _scene_packet=dict(sample=f,sample_fps=self.sample_fps,point=point,detections=dets,
                        raw=list(self.raw),clock=dict(self.clock),engine_events=list(self.engine_events),
                        visual_samples=dict(self.visual_samples),motion_samples=dict(self.motion_samples)))
            if packet is None and accepted and self.cfg['analyze'].get('verify_ground_contacts',True):
                from .ground_contact import ball_shadow,ball_blur_axis
                self.motion_samples[f]=ball_blur_axis(frame,[point['x'],point['y']]) if point and point.get('state')=='det' else None
                self.visual_samples[f]=ball_shadow(frame,[point['x'],point['y']]) if point and point.get('state')=='det' else None
            # Every received frame is current; no whole-video scene preparation.
            if hasattr(pose,'tracker'):
                pose.tracker.max_missed=max(2,round(self.cfg['analyze']['player'].get('max_missed',30)*self.sample_fps/source_fps))
                pose.tracker.prefer_observed_slots=True
            fresh_people=accepted and (not multi or snapshot is not None) and (force_models or self.last_people_t is None or t-self.last_people_t>=float(self.cfg['analyze'].get('stream_pose_interval_s',.20)))
            if fresh_people:
                full_people=force_models or self.last_people_full_t is None or t-self.last_people_full_t>=1.2
                if (multi or realtime and not full_people) and self.view=='side' and callable(getattr(type(pose),'realtime_frame',None)):
                    persons=pose.realtime_frame(frame,ball_detections=dets)
                else:
                    persons=pose.stream_frame(frame,ball_detections=dets) if callable(getattr(type(pose),'stream_frame',None)) else pose(frame,ball_detections=dets)
                    self.last_people_full_t=t
                self.last_people_t=t
                if self.identity:persons=self.identity.update(frame,persons,t)
                if multi:self.cached_people=persons
            elif multi:
                # Keep fresh pose context briefly; avoid per-frame optical flow cost.
                persons=self.cached_people if accepted and self.last_people_t is not None and t-self.last_people_t<=.25 else []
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
            if accepted:
                if not self.spans or self.spans[-1]['end']!=(previous_sample if packet is not None else f-1) or sparse or cut or (self.primary and self.primary.changed):
                    self.spans.append(dict(start=f,end=f,scene_id=f))
                else:self.spans[-1]['end']=f
        else:self.projections[f]=None
        # Three source frames at 30 FPS are a tenth of a second, not three
        # received samples. Keep enough points to fit each floor-flight leg.
        self.event_cfg['analyze']['events']['bounce_win']=max(2,round(self.sample_fps*.10))
        # Keep every observed ball sample, but don't rerun the full rolling
        # event window on every high-rate inference tick.
        if not (realtime or multi) or self.last_summary_t is None or cut or sparse or (self.primary and self.primary.changed) or t-self.last_summary_t>=float(acfg.get('stream_summary_interval_s',.30 if self.lane=='scene' else .10)):
            self.summary.update(self.raw,self.people,f,self.sample_fps,None,self.view if self.camera else 'side',self.event_cfg,self.labels,self.tracked,
                                self.projections,self.spans,mode=self.mode,frame_times={k:v['time'] for k,v in self.clock.items()},visual_samples=self.visual_samples,motion_samples=self.motion_samples,**({'engine_candidates':self.engine_events} if multi else {}))
            self.last_summary_t=t
        new=self.summary.event_log[self.event_cursor:];self.event_cursor=len(self.summary.event_log)
        added=self._remember_events([self._public_event(e) for e in new if e.get('type')=='bounce'])
        preview=[self._public_event(e) for e in getattr(self.summary,'provisional_events',[]) if e.get('type')=='bounce']
        preview=[e for e in preview if e['t']>self.review_until and not any(old['type']==e['type'] and old.get('player_label')==e.get('player_label') and abs(old['t']-e['t'])<.12 for old in self.events[-20:])]
        combined=sorted(self.events+preview,key=lambda e:e['t'])
        public_people=[dict(id=current_labels[p['id']],team=('A' if current_labels[p['id']]=='P1' else 'B') if self.mode=='singles' else ('A' if current_labels[p['id']] in ('P1','P2') else 'B'),
                            bbox=p['bbox']) for p in persons if p['id'] in current_labels]
        annotation=dict(frame=round(t*source_fps),time=t,fps=source_fps,sample_fps=self.sample_fps,width=frame.shape[1],height=frame.shape[0],
                        transport='frames',frame_index_is_estimated=True,view=self.view if self.camera else None,players=public_people,
                        ball=[point['x'],point['y']] if point and point.get('state') in ('det','pred') else None,
                        court_corners=(self.projections.get(f) or {}).get('corners'),
                        court_time=t,court_reset=court_reset,court_held=bool((self.projections.get(f) or {}).get('geometry_held')),
                        court_background_verified=bool((self.projections.get(f) or {}).get('background_verified')),
                        ball_state=point.get('state') if point else None,ball_seg=point.get('seg') if point else None,
                        ball_radius_px=point.get('radius_px') if point else None,
                        live_v2=multi,ball_independent=bool(detect_ball),primary_view=self.primary.status() if self.primary else None)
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
        return dict(_scene_context=dict(epoch=epoch,time=t,projection=self.projections.get(f),primary_view=self.primary.status() if self.primary else None,scene_id=self.primary.scene_id if self.primary else 0),type='frame_result',epoch=epoch,sequence=header['sequence'],annotation=annotation,events_delta=added,provisional_events=preview,
                    effective_camera=self.camera,source_time=t,source_fps=source_fps,sample_fps=self.sample_fps,
                    frame_processing_ms=round(elapsed*1000,1),received_fps=round(1/float(np.mean(self.intervals)),2) if self.intervals else 0,coverage_limited=sparse or self.sample_fps<source_fps*.6,
                    ball_diagnostics=dict(received_frames=self.frames_seen,candidate_frames=self.ball_candidate_frames,measured_frames=self.ball_measured_frames,candidates=self.ball_candidate_count,court_rejected_frames=self.court_rejected_frames,global_passes=self.global_passes,roi_passes=self.roi_passes,search_passes=self.search_passes,static_camera_hold=self.static_court is not None),
                    near_court_status=self.near.status() if self.near else dict(ready=False,message='Đang tìm góc sân trên khung hiện tại.'),
                    snapshot=dict(camera=self.camera,mode=self.mode,meta=dict(width=frame.shape[1],height=frame.shape[0],fps=source_fps,calibrated=False,
                                     near_court_status=self.near.status() if self.near else None,transport='frames'),
                                  summary=dict(duration_seconds=t,total_bounces=sum(e['type']=='bounce' and e.get('ground_contact') in ('confirmed','estimated') for e in combined),players=public_summary),
                                  heatmap=[dict(x=(x+.5)/24,y=(y+.5)/53,count=n) for (x,y),n in self.heat.items()],heatmap_space='normalized_court'))
