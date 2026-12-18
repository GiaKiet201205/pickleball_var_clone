"""HTTP API for uploading and analyzing pickleball match videos."""
from __future__ import annotations

import tempfile
import copy
import time
import math
import threading
import uuid
import bisect
from typing import Literal
from collections import defaultdict, deque, Counter
from pathlib import Path

import cv2
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Response, UploadFile, WebSocket, WebSocketDisconnect
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import asyncio
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .aicheckvar import router as aicheckvar_router
from pickvar.cancellation import AnalysisCancelled
from pickvar.config import load_config
from pickvar.court import COURT_L, COURT_W, NET_Y, CourtHomography
from pickvar.events import compute_events,timestamp_stream_events
from pickvar.near_court import apply_near_half_calls
from pickvar.ball_pixels import ring_fields
from pickvar.pipeline import analyze_camera
from pickvar.tracker import finalize_track
from pickvar.video_io import VIDEO_EXTS, sanitize
from pickvar.primary_view import restrict_events_to_scenes
from pickvar.automatic_calls import estimate_floor_contacts,consolidate_floor_contacts,same_floor_contact,fitted_side_landings

app = FastAPI(title="Pickleball Match Analyzer", version="1.0.0")
app.include_router(aicheckvar_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

_live_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='pickvar-live')
_scene_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='pickvar-scene')


async def run_in_threadpool(func,*args,**kwargs):
    """Keep warm-up and live frames on the same dedicated inference thread.

    The generic HTTP worker pool can switch CUDA/cuDNN thread-local caches
    after a health request, causing multi-second stalls between video frames.
    """
    loop=asyncio.get_running_loop()
    return await loop.run_in_executor(_live_executor,partial(func,*args,**kwargs))


@app.on_event('startup')
async def prepare_live_inference():
    from pickvar.model_pool import warm_live_models
    cfg=load_config();loop=asyncio.get_running_loop()
    await asyncio.gather(run_in_threadpool(warm_live_models,cfg,'ball'),
                         loop.run_in_executor(_scene_executor,partial(warm_live_models,cfg,'scene')))


_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_job_frames: dict[str, bytes] = {}
_client_sequences: dict[str, int] = {}
_HEATMAP_COLUMNS = 24
_HEATMAP_ROWS = 53


def _update_job(job_id: str, **values) -> None:
    with _jobs_lock:
        job=_jobs[job_id]
        if job.get('_cancel_event') and job['_cancel_event'].is_set() and values.get('state') not in ('cancelled','cancelling'):
            raise AnalysisCancelled()
        job.update(values)


def _check_job_cancelled(job_id):
    with _jobs_lock:
        job=_jobs.get(job_id)
        if job is None or job.get('_cancel_event') and job['_cancel_event'].is_set():raise AnalysisCancelled()


def _cancel_job_locked(job):
    if job['state'] not in ('queued','processing','cancelling'):return
    job.setdefault('_cancel_event',threading.Event()).set()
    queued=job['state']=='queued'
    job.update(state='cancelled' if queued else 'cancelling',stage='Đã hủy phân tích' if queued else 'Đang dừng phân tích video trước')
    future=job.get('_future')
    if queued and (future is None or future.cancel()):
        path=job.get('_video_path')
        if path:path.unlink(missing_ok=True)


def _player_tracks(result: dict) -> dict[int, dict]:
    tracks: dict[int, dict] = defaultdict(lambda: {"samples": [], "scene_samples": [], "image_x": [], "image_y": []})
    for frame_people in result["players"].values():
        for person in frame_people:
            track = tracks[person["id"]]
            track["image_x"].append((person["bbox"][0] + person["bbox"][2]) / 2)
            track["image_y"].append((person["bbox"][1] + person["bbox"][3]) / 2)
            track['last_state'] = person.get('state', 'det')
            if person.get('scene_xy') is not None:
                track['scene_samples'].append(person['scene_xy'])
            ankles = [point for point in person.get("ankles_court", []) if point is not None]
            if not ankles and person.get("court_xy") is not None:
                ankles = [person["court_xy"]]
            if ankles:
                track["samples"].append(
                    (
                        sum(point[0] for point in ankles) / len(ankles),
                        sum(point[1] for point in ankles) / len(ankles),
                    )
                )
    return tracks


def _motion_score(track: dict) -> float:
    xs, ys = track["image_x"], track["image_y"]
    if len(xs) < 3:
        return 0.0
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    var = sum((x - mx) ** 2 + (y - my) ** 2 for x, y in zip(xs, ys)) / len(xs)
    return (var ** 0.5) * min(len(xs), 60)


def _assign_player_labels(
    tracks: dict[int, dict], calibrated: bool, height: int, mode: str, width: int = 1280,
    active_ids: set[int] | None = None, previous_labels: dict[int, str] | None = None,
) -> dict[int, str]:
    previous_labels = dict(previous_labels or {})
    if active_ids is not None:
        occupied = {previous_labels[tid] for tid in active_ids if tid in previous_labels}
        proposals = []
        for tid in active_ids - previous_labels.keys():
            track = tracks.get(tid)
            if not track or not track['image_x']:
                continue
            for old_id, label in previous_labels.items():
                old = tracks.get(old_id)
                if old_id in active_ids or label in occupied or not old or not old['image_x']:
                    continue
                distance = ((track['image_x'][-1] - old['image_x'][-1]) ** 2 +
                            (track['image_y'][-1] - old['image_y'][-1]) ** 2) ** .5
                if distance < max(width, height) * .15:
                    proposals.append((distance, tid, label))
        # Reconnect a replacement ID to its last visible public slot, even
        # when the player has run around the net into the other image half.
        for _, tid, label in sorted(proposals):
            if tid not in previous_labels and label not in occupied:
                previous_labels[tid] = label
                occupied.add(label)
    sides: dict[str, list[tuple[int, dict]]] = {"A": [], "B": []}
    for tracker_id, track in tracks.items():
        if active_ids is not None and tracker_id not in active_ids:
            continue
        if not track["image_x"]:
            continue
        mean_x = sum(track["image_x"]) / len(track["image_x"])
        mean_y = sum(track["image_y"]) / len(track["image_y"])

        # Khi chưa hiệu chuẩn sân: loại khán giả hàng trên cùng và trọng tài đứng sát mép biên
        if not calibrated and not track.get('scene_samples'):
            if mean_y < height * 0.18:
                continue
            if mean_x < width * 0.12 or mean_x > width * 0.88:
                continue

        if tracker_id in previous_labels:
            side = _team_for_player(previous_labels[tracker_id], mode)
        elif track.get('scene_samples'):
            court_y = sum(point[1] for point in track['scene_samples']) / len(track['scene_samples'])
            side = 'A' if court_y < .5 else 'B'
        elif calibrated and track["samples"]:
            court_y = sum(point[1] for point in track["samples"]) / len(track["samples"])
            side = "A" if court_y < NET_Y else "B"
        else:
            side = "A" if mean_y >= height / 2 else "B"
        sides[side].append((tracker_id, track))

    player_ids = (
        {"A": ("P1",), "B": ("P2",)}
        if mode == "singles"
        else {"A": ("P1", "P2"), "B": ("P3", "P4")}
    )
    labels: dict[int, str] = {}
    for side, side_labels in player_ids.items():
        candidates = sorted(sides[side], key=lambda item: (
            item[1].get('last_state', 'det') != 'pred' if active_ids is not None else True,
            item[0] in previous_labels, _motion_score(item[1])
        ), reverse=True)[
            : len(side_labels)
        ]
        candidates.sort(
            key=lambda item: (
                sum(point[0] for point in item[1]["samples"]) / len(item[1]["samples"])
                if item[1]["samples"]
                else (sum(point[0] for point in item[1]['scene_samples']) / len(item[1]['scene_samples'])
                      if item[1].get('scene_samples') else sum(item[1]["image_x"]) / len(item[1]["image_x"]))
            )
        )
        # Preserve labels of visible players. A retired historical track must
        # never hide a new visible ID, nor reorder its teammate's public label.
        occupied = set()
        for tracker_id, _ in candidates:
            label = previous_labels.get(tracker_id)
            if label in side_labels and label not in occupied:
                labels[tracker_id] = label
                occupied.add(label)
        free_labels = iter(label for label in side_labels if label not in occupied)
        for tracker_id, _ in candidates:
            if tracker_id not in labels:
                labels[tracker_id] = next(free_labels)
    if active_ids is not None:
        public_ids = ('P1', 'P2') if mode == 'singles' else ('P1', 'P2', 'P3', 'P4')
        free_labels = iter(label for label in public_ids if label not in labels.values())
        # Visibility must not depend on an uncertain team assignment for a
        # newly acquired ID. Fill vacant slots instead of hiding that person.
        for tid in sorted(active_ids - labels.keys()):
            label = next(free_labels, None)
            if label is None:
                break
            labels[tid] = label
    return labels


def _team_for_player(label: str, mode: str) -> str:
    if mode == "singles":
        return "A" if label == "P1" else "B"
    return "A" if label in ("P1", "P2") else "B"


def _player_summary(
    result: dict, mode: str = "doubles", player_labels: dict[int, str] | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    tracks = _player_tracks(result)
    labels = _assign_player_labels(
        tracks,
        result["meta"]["calibrated"],
        result["meta"]["height"],
        mode,
        result["meta"].get("width", 1280),
    )
    if result['meta'].get('stable_player_ids'):
        labels={tid:f'P{tid}' for tid in tracks}
    if player_labels is not None:
        labels = {tid: label for tid, label in player_labels.items() if tid in tracks}
    events = []
    for event in result['events']:
        if event['type']!='bounce':continue
        public_event = dict(event)
        public_event.setdefault('frame_exact',event.get('frame',event.get('t',0)*result['meta'].get('fps',30)))
        if event['type']=='bounce' and event.get('ground_contact') not in ('confirmed','estimated'):
            for field in ('verdict','signed_dist_m','close_call'):public_event.pop(field,None)
        events.append(public_event)

    players = [
        {
            "id": label,
            "team": _team_for_player(label, mode),
            "hit_count": 0,
            "tracked_frames": sum(len(tracks[tid]["image_y"]) for tid, value in labels.items() if value == label),
        }
        for label in set(labels.values())
    ]
    players.sort(key=lambda player: player["id"])

    heat: dict[tuple[int, int], int] = defaultdict(int)
    calibrated = result['meta']['calibrated']
    selected_ids = set(labels)
    for frame_people in result['players'].values():
        for person in frame_people:
            if person['id'] not in selected_ids or person.get('state','det') == 'pred':
                continue
            if calibrated:
                ankles = [point for point in person.get('ankles_court', []) if point is not None]
                if not ankles and person.get('court_xy') is not None:
                    ankles = [person['court_xy']]
                if not ankles:
                    continue
                x = sum(point[0] for point in ankles)/len(ankles)/COURT_W
                y = sum(point[1] for point in ankles)/len(ankles)/COURT_L
            else:
                position = person.get('scene_xy')
                if position is None or len(position) != 2:
                    continue
                x,y = position
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            if not (-.4 <= x <= 1.4 and -.5 <= y <= 1.5):
                continue
            column = min(_HEATMAP_COLUMNS-1,max(0,int(x*_HEATMAP_COLUMNS)))
            row = min(_HEATMAP_ROWS-1,max(0,int(y*_HEATMAP_ROWS)))
            heat[(column,row)] += 1

    heatmap = [
        {
            "x": round((column + 0.5) / _HEATMAP_COLUMNS * (COURT_W if calibrated else 1), 4),
            "y": round((row + 0.5) / _HEATMAP_ROWS * (COURT_L if calibrated else 1), 4),
            "count": count,
        }
        for (column, row), count in heat.items()
    ]
    return players, events, heatmap


class LiveEventSummary:
    """Commit settled events once; re-evaluate only the bounded trailing window."""

    def __init__(self):
        self.cutoff = float('-inf')
        self.hits = Counter()
        self.bounces = 0
        self.history = deque(maxlen=8)
        self.near_history = deque(maxlen=8)
        self.line_calls = []
        self.closed_at = None
        self.scene_id = None
        self.event_log = []
        self.provisional_events = []
        self.floor_candidates = []
        self.bounce_rejections=Counter()
        self.settled_ground_candidates=[]

    @staticmethod
    def limits(fps, cfg):
        tracker, events = cfg['analyze']['tracker'], cfg['analyze']['events']
        guard = max(round(fps), tracker['max_interp'] + tracker['min_seg_len'] + 4*events['bounce_win'])
        window = max(round(6*fps), round(3*fps)+2*guard)
        return guard, window

    def update(self, raw, players, frame, fps, court, view, cfg, labels, tracked_frames, near_projections=None,analysis_spans=None,mode="doubles",frame_times=None,visual_samples=None,motion_samples=None,engine_candidates=None,contact_guard=None):
        tracker = cfg['analyze']['tracker']
        ball = finalize_track(raw, tracker['max_interp'], tracker['min_seg_len'])
        events = restrict_events_to_scenes(compute_events(ball, players, court, fps, view, cfg),analysis_spans)
        if frame_times is not None:events=timestamp_stream_events(events,ball,frame_times,fps)
        candidates=[]
        if engine_candidates is not None:
            # A kink is a candidate, not proof of contact. Run the same
            # racket/occlusion/shadow and measured-flight checks as before.
            candidates=restrict_events_to_scenes(engine_candidates,analysis_spans)
            events=sorted(events+candidates,key=lambda e:e['frame_exact'])
        if visual_samples is not None:
            from pickvar.ground_contact import verify_ground_contacts,shadow_landings
            events=verify_ground_contacts(None,events,ball,players,fps,view,visual_samples)
            direct=restrict_events_to_scenes(shadow_landings(ball,visual_samples,fps),analysis_spans)
            events=sorted(events+direct,key=lambda e:e['frame_exact'])
        if view=="side":
            events+=restrict_events_to_scenes(fitted_side_landings(ball,events,players,fps,motion_samples,
                small_ball_recovery=cfg['analyze'].get('buffered_strict_floor',False),
                perspective_recovery=cfg['analyze'].get('buffered_strict_floor',False),
                image_scale=getattr(contact_guard,'scale',1.)),analysis_spans)
        events=consolidate_floor_contacts(estimate_floor_contacts(events,ball,fps,view,players),ball,fps)
        from pickvar.contact_localization import refine_bounce_locations
        events=refine_bounce_locations(events,ball,fps,view)
        if near_projections:
            events=apply_near_half_calls(events,players,near_projections,fps,cfg,automatic=True,
                image_scale=getattr(contact_guard,'scale',1.))
            if cfg['analyze'].get('contact_bounds_policy',True):
                from pickvar.paint_geometry import apply_court_bounds
                localized=[e for e in events if e['type']=='bounce' and e.get('ground_contact') in ('confirmed','estimated')]
                existing=[e for e in localized if e.get('verdict') in ('IN','OUT')]
                classified={(e['frame'],e.get('source')):e for e in apply_court_bounds(existing,localized,near_projections,analysis_spans)}
                events=[classified.get((e['frame'],e.get('source')),e) for e in events]
        contact_context_events=events
        events=[e for e in events if e['type']=='bounce']
        if cfg['analyze']['court'].get('strict_var', False):
            from pickvar.adjudication import strict_candidate
            events=[strict_candidate(e) if e['type']=='bounce' else e for e in events]
        tail_calls=[]
        previous_floors=self.floor_candidates
        self.floor_candidates=[e for e in events if e['type']=='bounce' and e.get('verdict') and e.get('ground_contact') in ('confirmed','estimated')]
        guard, _ = self.limits(fps, cfg)
        cutoff = max(self.cutoff,frame-guard)
        self.provisional_events=[]
        tail_hits, tail_bounces = [], 0
        for event in events:
            if event['frame_exact'] <= self.cutoff:
                continue
            # A curved fit with just two outgoing samples can put the break
            # too early. Confirm it on the next received frame, not at EOF.
            if (event.get('source')=='curved_side_floor' and event.get('ground_contact')=='estimated'
                and event['frame_exact']>cutoff and not any(same_floor_contact(event,old,fps) for old in previous_floors)):
                continue
            public = dict(event)
            # The v2 engine confirms after enough later measurements. Settle
            # early only when independent ground-contact checks also pass.
            engine_confirmed=engine_candidates is not None and event.get("ground_contact") in ("confirmed","estimated") and any(e.get("engine_status")=="confirmed" and e.get("type")=="bounce" and same_floor_contact(event,e,fps) for e in candidates)
            settled=event["frame_exact"]<=cutoff or engine_confirmed
            if settled and cfg['analyze'].get('buffered_verified_calls',False) and event['type']=='bounce':
                # Geometry alone cannot distinguish a racket strike from a
                # bounce. Run the same anatomical safeguards before any
                # buffered IN/OUT is published, not only in the EOF pass.
                if event.get('ground_contact') in ('confirmed','estimated') and event.get('verdict') in ('IN','OUT'):
                    if view=='side' and cfg['analyze'].get('buffered_strict_floor',False):
                        from pickvar.buffered_floor_evidence import check_buffered_call
                        evidence,reason=check_buffered_call(event,ball,players,fps,
                            getattr(contact_guard,'scale',1.),visual_samples,contact_guard,contact_context_events,analysis_spans)
                        if evidence:
                            public['ground_publication_evidence']=event['ground_publication_evidence']=evidence
                            if evidence=='bounded_gap_rebound':
                                public['unmeasured_contact']=event['unmeasured_contact']=True
                    else:
                        reason=contact_guard(event,players,ball,contact_context_events,analysis_spans) if contact_guard else None
                    if reason:
                        self.bounce_rejections[reason]+=1
                        rejected=dict(event,ground_contact='rejected',ground_evidence=reason,proposal_status='deferred',review_reason=reason)
                        rejected.pop('verdict',None);rejected.pop('spatial_verdict',None)
                        rejected.pop('verified_boundary',None)
                        self.settled_ground_candidates.append(rejected)
                        continue
                if event.get('ground_contact') in ('confirmed','estimated'):
                    if not any(same_floor_contact(event,old,fps) for old in self.settled_ground_candidates[-8:]):
                        self.settled_ground_candidates.append(dict(event))
                        if event.get('verdict') not in ('IN','OUT'):
                            self.bounce_rejections[event.get('line_call_reason') or event.get('line_call_status') or 'unclassified']+=1
                else:
                    self.bounce_rejections[event.get('ground_evidence') or 'ground_unconfirmed']+=1
                    if event.get('ground_contact')=='rejected' and event.get('review_reason')=='above_floor_limit':
                        self.settled_ground_candidates.append(dict(event))
            public["event_status"]="settled" if settled else "provisional"
            if event.get('scene_id')!=self.scene_id:
                self.closed_at=None;self.scene_id=event.get('scene_id')
            if event['type'] == 'hit':
                public['player_label'] = labels.get(event['player_id'])
            if event['type']=='hit' and self.closed_at is not None and event['frame_exact']-self.closed_at>=fps:
                self.closed_at=None
            if self.closed_at is not None and event['type']=='bounce' and event['frame_exact']>self.closed_at:
                public['after_rally_end']=True
                public['verdict']=event.get('spatial_verdict',event.get('verdict'))
            if event.get('fault') and event['type']=='hit' and event['frame_exact']<=cutoff:
                self.closed_at=event['frame_exact']
            duplicate_floor=event['type']=='bounce' and any(same_floor_contact(event,old,fps) for old in self.near_history)
            if event['type']=='bounce' and event.get('ground_contact') in ('confirmed','estimated') and public.get('verdict') and not duplicate_floor:
                if settled:
                    self.near_history.append(public)
                    if event['verdict']=='OUT':self.closed_at=event['frame_exact']
                else:tail_calls.append(public)
            if not settled and not duplicate_floor and (event['type']=='hit' or event['type']=='bounce' and public.get('verdict') and event.get('ground_contact') in ('confirmed','estimated')):
                public['needs_review']=True;self.provisional_events.append(public)
            if settled:
                if event['type']=='hit' or (event['type']=='bounce' and public.get('verdict') and not duplicate_floor):
                    self.event_log.append(public)
                if event['type'] == 'hit' and public['player_label']:
                    self.hits[public['player_label']] += 1
                    self.history.append(public)
                elif event['type'] == 'bounce' and not duplicate_floor and event.get('ground_contact') in ('confirmed','estimated'):
                    self.bounces += 1
            elif event['type'] == 'hit' and public['player_label']:
                tail_hits.append(public)
            elif event['type'] == 'bounce' and event.get('ground_contact') in ('confirmed','estimated'):
                tail_bounces += 1
        self.cutoff = cutoff
        self.line_calls=(list(self.near_history)+tail_calls)[-8:]
        counts = self.hits + Counter(event['player_label'] for event in tail_hits)
        summary_players = [dict(id=label, hit_count=counts[label], tracked_frames=tracked_frames[label])
                           for label in sorted(set(labels.values()))]
        return summary_players, self.bounces+tail_bounces, (list(self.history)+tail_hits)[-8:]


def _run_analysis(
    job_id: str, video_path: Path, camera: str, original_name: str, mode: str, buffered: bool=False
) -> None:
    try:
        _check_job_cancelled(job_id)
        check_cancelled=lambda:_check_job_cancelled(job_id)
        cfg = load_config()
        cfg['analyze'].setdefault('player', {})['player_count'] = 2 if mode == 'singles' else 4
        cfg['analyze']['reuse_calibration'] = False
        cfg['analyze']['write_preview'] = False
        binary_upload=bool(cfg['analyze'].get('web_binary_estimates',True))
        if binary_upload:
            # Batch only: use the validated experimental stages; live streaming
            # remains on its separate legacy path.
            cfg['analyze'].update(bounce_v81_experimental=True,bounce_v82_experimental=True,
                track_backfill_experimental=True,near_paint_experimental=True,
                near_paint_hybrid_experimental=True,contact_proxy_experimental=True,
                full_court_geometry_experimental=True,batch_use_pose=True)
        if buffered:
            cfg['analyze']['side_court_scope']='full'
            # Fast sequential mode retains the full V8.2 final pass; avoid
            # repeating four tiles and a second ROI search on every frame.
            cfg['analyze'].update(buffered_fast=True,buffered_court_refine=True,
                buffered_verified_calls=True,buffered_strict_floor=True,contact_bounds_policy=True,
                ball_imgsz=max(1280,int(cfg['analyze'].get('ball_imgsz',1536))),
                ball_tile_imgsz=max(640,int(cfg['analyze'].get('ball_tile_imgsz',960))),pose_imgsz=768,pose_stride=5)
            cfg['analyze']['tracker']['max_interp']=max(5,cfg['analyze']['tracker']['max_interp'])
            cfg['analyze']['tracker']['max_missed']=max(5,cfg['analyze']['tracker']['max_missed'])
            # Avoid whole-video background prepasses before first frame.
            cfg['analyze']['ball_background_filter']=False
            cfg['analyze'].setdefault('player',{})['background_recovery']=False
        print(f"[VAR] start: binary_upload={binary_upload} buffered={buffered} camera={camera}",flush=True)
        _update_job(job_id, state="processing", stage="Đang phân tích video", progress=5,
                    binary_upload=binary_upload,buffered=buffered,ready_through=0.,live_summary={"total_hits": 0, "total_bounces": 0, "players": []})
        raw = deque()
        recent_frames = deque()
        near_projections = {}
        visual_samples, motion_samples = {}, {}
        analysis_spans = []
        near_keys = deque()
        live_counts = LiveEventSummary()
        live_started=time.perf_counter()
        tracked_frames = Counter()
        observed_players: dict[int, list[dict]] = {}
        annotations: list[dict] = []
        ready_count=0
        buffered_measured=0
        event_work_s=0.
        label_history: dict[int, str] = {}
        meta: dict = {}
        labels: dict = {}

        def update_progress(frame: int, total: int) -> None:
            check_cancelled()
            progress = 5 + int(90 * frame / total) if total else 5
            _update_job(
                job_id,
                stage="Sequential VAR · xử lý trước video" if buffered else "Đang nhận diện sân và bóng (toàn bộ video)",
                progress=min(progress, 95),
                processed_frames=frame+1 if buffered else frame,
                total_frames=total,
            )

        def update_live_frame(
            frame: int,
            ball: dict | None,
            persons: list[dict],
            fps: float,
            video_meta: dict,
            court: CourtHomography | None,
            image,
        ) -> None:
            nonlocal labels,ready_count,buffered_measured,event_work_s
            check_cancelled()
            primary=video_meta.get('primary_view')
            if primary is None or primary['accepted']:
                scene_id=primary['scene_id'] if primary else 0
                if analysis_spans and analysis_spans[-1]['scene_id']==scene_id and analysis_spans[-1]['end']==frame-1:
                    analysis_spans[-1]['end']=frame
                else:analysis_spans.append(dict(start=frame,end=frame,scene_id=scene_id))
            elif primary:
                live_counts.closed_at=frame
            for recovered in video_meta.get('recovered_ball_points',[]):
                point=recovered['point'];k=point['f']
                if k<ready_count:continue  # never rewrite published annotations
                for i in range(len(raw)-1,-1,-1):
                    if raw[i]['f']==k and raw[i].get('state')=='pred':
                        raw[i]=point
                        if recovered.get('shadow') is not None:visual_samples[k]=recovered['shadow']
                        if recovered.get('motion') is not None:motion_samples[k]=recovered['motion']
                        break
            for p in video_meta.get('acquired_display',[]):
                if ready_count<=p['f']<len(annotations):
                    annotations[p['f']]['_acquired_ball']=p
            for gap in video_meta.get('display_gap_pixels',[]):
                if 0<=gap['f']<len(annotations):annotations[gap['f']]['_display_gap_pixel']=gap
            if ball:
                raw.append(ball)
            if video_meta.get('ball_ground_observation') is not None:
                visual_samples[frame]=video_meta['ball_ground_observation']
            if video_meta.get('ball_motion_observation') is not None:
                motion_samples[frame]=video_meta['ball_motion_observation']
            if persons:
                observed_players[frame] = persons
                recent_frames.append(frame)
            if video_meta.get('near_court_changed') or frame==0:
                if 'near_court' in video_meta:
                    near_projections[frame]=video_meta['near_court']
                    near_keys.append(frame)
            _, window = live_counts.limits(fps, cfg)
            while len(near_keys)>1 and near_keys[1] <= frame-window:
                near_projections.pop(near_keys.popleft(),None)
            while raw and raw[0]['f'] < frame-window:
                raw.popleft()
            for samples in (visual_samples,motion_samples):
                for old_frame in list(samples):
                    if old_frame<frame-window:del samples[old_frame]
            while recent_frames and recent_frames[0] < frame-window:
                observed_players.pop(recent_frames.popleft(), None)
            meta.update(
                calibrated=court is not None,
                height=video_meta["height"],
                width=video_meta["width"],
            )
            frame_interval = max(1, round(fps / (2 if buffered else 10)))
            active_ids = {person['id'] for person in persons}
            # A detector can acquire/replace IDs between the 10 Hz UI ticks.
            # Public-name throttling must never hide those measured people.
            if video_meta.get('stable_player_ids'):
                labels={tid:f'P{tid}' for tid in active_ids};label_history.update(labels)
            elif frame % frame_interval == 0 or active_ids != set(labels):
                tracks = _player_tracks({"players": observed_players})
                labels = _assign_player_labels(
                    tracks, court is not None, video_meta["height"], mode, video_meta["width"],
                    active_ids=active_ids, previous_labels=label_history,
                )
                label_history.update(labels)
            live_people = []
            for person in persons:
                label = labels.get(person["id"])
                if label:
                    tracked_frames[label] += 1
                    live_people.append(
                        {
                            "bbox": person["bbox"],
                            "id": label,
                            "team": _team_for_player(label, mode),
                            "track_id": person.get("detector_track_id",person["id"]),
                            "state": person.get("state","det"),
                            "image_supported": person.get("image_supported",False),
                        }
                    )

            annotation = {
                "frame": frame,
                "scene_id": (video_meta.get("primary_view") or {}).get("scene_id", 0),
                "time": video_meta.get("frame_time", frame / fps),
                "fps": fps,
                "view": cfg['cameras'][video_meta.get('effective_camera',camera)]['view'],
                "buffered_file":buffered,
                **ring_fields(ball),
                "ball_state": ball.get("state") if ball else None,
                "ball_seg": ball.get("seg") if ball else None,
                "ball": [round(ball["x"], 1), round(ball["y"], 1)] if ball and ball.get("state") in ("det","pred") else None,
                "court_corners":(video_meta.get("near_court") or {}).get("corners"),
                "court_held":bool((video_meta.get("near_court") or {}).get("geometry_held")),
                "court_background_verified":bool((video_meta.get("near_court") or {}).get("background_verified")),
                "players": live_people,
                "player_sample":bool(video_meta.get("player_sample")),
                "primary_view":video_meta.get("primary_view"),
            }
            annotations.append(annotation)
            with _jobs_lock:
                _jobs[job_id]["_annotations"] = annotations

            if frame % frame_interval:
                return
            changes = {
                "live_meta":dict(meta,fps=fps,stable_player_ids=video_meta.get('stable_player_ids',False)),
                "primary_view":video_meta.get("primary_view"),
                "near_court_status": video_meta.get("near_court_status"),
                'effective_camera':video_meta.get('effective_camera',camera),
                'camera_selection':video_meta.get('camera_selection'),
                "processed_frames": frame+1 if buffered else frame,
                "processed_seconds": annotation["time"],
                "live_frame": {"frame": frame, "time": round(frame / fps, 3)},
            }
            if binary_upload and not buffered:
                # Do not emit provisional legacy line calls while the offline
                # V8.2 + measured-paint stages are still running.
                changes['ready_through']=annotation['time']
                changes['analysis_fps']=round((frame+1)/max(.001,time.perf_counter()-live_started),2)
                changes['source_fps']=fps
            elif buffered or frame % max(1, round(fps * .5)) < frame_interval:
                event_started=time.perf_counter()
                summary_players, bounces, hit_events = live_counts.update(
                    raw, observed_players, frame, fps, court, cfg['cameras'][video_meta.get('effective_camera',camera)]['view'],
                    cfg, label_history, tracked_frames, near_projections,analysis_spans,mode=mode,
                    visual_samples=visual_samples,motion_samples=motion_samples,
                    contact_guard=video_meta.get("buffered_contact_guard") if buffered else None,
                )
                for player in summary_players:
                    player['team'] = _team_for_player(player['id'], mode)
                changes['live_summary'] = {
                    'total_hits': sum(player['hit_count'] for player in summary_players),
                    'total_bounces': bounces, 'players': summary_players,
                }
                changes['live_events'] = hit_events
                # Buffered playback publishes only settled estimates; V8.2
                # still runs at EOF and replaces them with final results.
                changes['live_line_calls'] = [] if buffered else live_counts.line_calls
                changes['_events'] = [dict(e,ground_time=annotations[max(0,min(len(annotations)-1,round(e.get('ground_frame',e['frame']))))]['time']) for e in live_counts.event_log if e.get('type')=='bounce' and e.get('verdict') in ('IN','OUT')] if buffered else list(live_counts.event_log)
                guard,_=live_counts.limits(fps,cfg)
                ready_frame=max(0,frame-guard)
                ready_annotation=annotations[min(ready_frame,len(annotations)-1)]
                if buffered:
                    # Publish a sealed prefix only. Use future measurements already
                    # decoded inside the guard window to fill short measured gaps.
                    target=min(len(annotations),max(0,int(live_counts.cutoff)+1))
                    clean={int(p['f']):p for p in finalize_track(raw,cfg['analyze']['tracker']['max_interp'],cfg['analyze']['tracker']['min_seg_len'])}
                    with _jobs_lock:
                        for i in range(ready_count,target):
                            a=annotations[i];p=clean.get(a['frame'])
                            acquired=a.pop('_acquired_ball',None)
                            if acquired is not None and (p is None or p.get('state')=='interp'):p=acquired
                            if a.get('primary_view') and not a['primary_view']['accepted']:p=None
                            a['ball']=[p['x'],p['y']] if p else None
                            a['ball_state']=p['state'] if p else None
                            a['ball_seg']=p['seg'] if p else None
                            a['ball_bracketed']=bool(p and p['state']=='interp')
                            a.update(ring_fields(p,a.pop('_display_gap_pixel',None)))
                            buffered_measured+=int(bool(p and p['state']=='det'))
                    ready_count=max(ready_count,target)
                    changes.update(_ready_annotation_count=ready_count,ready_frames=ready_count,buffered_measured_frames=buffered_measured,
                                   ready_through=annotations[ready_count-1]['time'] if ready_count else 0.)
                else:
                    changes['ready_through']=ready_annotation['time'] if frame>=guard else 0.
                changes['analysis_fps']=round((frame+1)/max(.001,time.perf_counter()-live_started),2)
                changes['source_fps']=fps
                event_work_s+=time.perf_counter()-event_started
                if buffered:
                    changes['bounce_recovery']=video_meta.get('bounce_recovery_stats',{})
                    changes['bounce_rejections']=dict(live_counts.bounce_rejections)
                    changes['court_checks']=video_meta.get('sequential_court_checks',{})
                    stage=video_meta.get('sequential_timing',{})
                    ms=lambda value:round(1000*value/max(1,frame+1),2)
                    stages={key:ms(stage.get(key,0.)) for key in ('decode','court','ball','players','paint')}
                    stages['events']=ms(event_work_s)
                    stages['other']=max(0.,round(ms(time.perf_counter()-live_started)-sum(stages.values()),2))
                    changes['stage_ms']=stages
            _update_job(job_id, **changes)

        result = analyze_camera(
            video_path,
            camera,
            cfg,
            use_pose=cfg["analyze"].get("batch_use_pose",True),
            progress=update_progress,
            on_frame=update_live_frame,
            check_cancelled=check_cancelled,
        )
        check_cancelled()
        players, events, heatmap = _player_summary(result, mode, label_history)
        bounces = [event for event in events if event["type"] == "bounce" and event.get('ground_contact') in ('confirmed','estimated')]
        landing_estimates=[]
        contact_markers=[]
        if binary_upload:
            from pickvar.paint_geometry import public_landing_estimates, public_contact_markers, apply_court_bounds
            geometry=result["full_court_geometry"]
            landing_estimates=public_landing_estimates(result["events"],geometry)
            contact_markers=public_contact_markers(result["events"],geometry)
            if buffered:
                from pickvar.buffered_landings import reconcile_buffered_landings,final_verified_candidates
                # Completion is not a reset of previously settled observations.
                # V8.2 can explicitly correct or withdraw a call when a
                # matching contact was rejected as racket/volley. Mere
                # absence from the final list does not erase a valid call.
                frame_times={a['frame']:a['time'] for a in annotations}
                from pickvar.bounce_v81 import above_visible_floor
                snapshots=result.get('court_projections',{})
                from bisect import bisect_right
                keys=sorted(int(k) for k in snapshots)
                def poster_rejection(e):
                    f=int(round(e.get('ground_frame',e['frame'])))
                    i=bisect_right(keys,f)-1
                    if i<0 or f-keys[i]>result['meta']['fps']:return False
                    span=next((s for s in result['meta'].get('analysis_spans',[]) if s['start']<=f<=s['end']),None)
                    if span is not None and (keys[i]<span['start'] or e.get('scene_id',span['scene_id'])!=span['scene_id']):return False
                    snapshot=snapshots.get(keys[i],snapshots.get(str(keys[i])))
                    return above_visible_floor(snapshot,e.get('image_xy'),max(result['meta']['width'],result['meta']['height'])/1280.)
                floor_rejected=[dict(e,proposal_status='deferred',review_reason='above_floor_limit')
                    for e in live_counts.event_log if e.get('type')=='bounce' and poster_rejection(e)]
                landing_estimates=[e for e in landing_estimates if not poster_rejection(e)]
                contact_markers=[e for e in contact_markers if not poster_rejection(e)]
                strict_policy=result['meta']['view']=='side' and cfg['analyze'].get('buffered_strict_floor',False)
                paint_conflicts=[]
                if strict_policy:
                    # The final paint pass localizes proposals, but never
                    # upgrades a speculative impact into a coloured call.
                    # Only candidates independently checked against measured
                    # flight + exact-frame pose enter final reconciliation.
                    landing_estimates,paint_conflicts=final_verified_candidates(
                        [e for e in result.get('verified_buffered_landings',[]) if not poster_rejection(e)],
                        landing_estimates,result['meta']['fps'],max(result['meta']['width'],result['meta']['height'])/1280.)
                    contact_markers=[]
                landing_estimates,landing_audit=reconcile_buffered_landings(
                    live_counts.event_log,landing_estimates,result['meta']['fps'],frame_times,
                    rejected=list(result.get('bounce_v81',{}).get('deferred',()))+floor_rejected+result.get('strict_floor_rejected',[])+paint_conflicts,
                    require_ground_proof=strict_policy,
                    buffered_rejected=[e for e in live_counts.settled_ground_candidates if e.get('ground_contact')=='rejected'],
                    image_scale=max(result['meta']['width'],result['meta']['height'])/1280.)
                result['meta']['landing_reconciliation']=landing_audit
                print("[VAR] buffered landing reconciliation:",landing_audit,flush=True)
                result['meta']['verified_buffered_calls']=True
                result['meta']['contact_bounds_policy']='measured_paint_only'
                trajectory_exits=[]
            else:
                landing_estimates=apply_court_bounds(landing_estimates,contact_markers,
                    result.get('court_projections',{}),result['meta'].get('analysis_spans'))
                result['meta']['contact_bounds_policy']='inside_in_outside_out'
                trajectory_exits=result.get("trajectory_exits",[])
            result["meta"]["trajectory_exit_count"]=len(trajectory_exits)
            print("[VAR] OUT trajectory (inferred, no ground contact):",[(e["frame"],round(e["t"],3)) for e in trajectory_exits],flush=True)
            result["meta"]["trajectory_landing_estimate_count"]=sum(e.get("result_kind")=="trajectory_landing_estimate" for e in landing_estimates)
            result["meta"]["binary_upload"]=True
            result["meta"]["landing_estimate_counts"]={str(code):sum(e["decision_code"]==code and e.get("result_kind")=="single_camera_estimate" for e in landing_estimates) for code in (1,2)}
            result["meta"]["without_binary_estimate"]=geometry["withheld_count"]
            retained=result["bounce_v81"]["retained"]
            deferred=result["bounce_v81"]["deferred"]
            published={(e["frame"],e["source"]) for e in landing_estimates}
            blocked=Counter()
            for row in geometry["rows"]:
                if (row["frame"],row["source"]) in published:continue
                status=row["geometry"]["geometric_status"]
                reason=row["geometry"]["reason"]
                if row["proxy_status"] not in ("proxy","fitted_proxy","bounded_proxy"):reason="proxy:"+row["proxy_status"]
                elif status=="CLOSE":reason="close_to_boundary"
                elif status in ("IN","OUT") and "diagnostic_binary_code" not in row:reason="band_disagreement"
                elif "diagnostic_binary_code" in row:reason="publication_mismatch"
                blocked[reason]+=1
            if len(retained)>len(geometry["rows"]):blocked["missing_geometry_row"]+=len(retained)-len(geometry["rows"])
            diagnostic=dict(retained=len(retained),deferred=len(deferred),
                measured_contact=sum(row["proxy_status"] in ("proxy","bounded_proxy") for row in geometry["rows"]),
                fitted_contact=sum(row["proxy_status"]=="fitted_proxy" for row in geometry["rows"]),
                geometry_rows=len(geometry["rows"]),published=len(landing_estimates),
                same_frame_rechecks=sum(row.get("projection_recovery")=="same_frame_paint_recheck" for row in geometry["rows"]),
                blocked=dict(blocked),deferred_reasons=dict(Counter(e.get("review_reason","unspecified") for e in deferred)))
            result["meta"]["landing_diagnostics"]=diagnostic
            print("[VAR] observations:",result["meta"].get("contact_observations",{}),flush=True)
            print("[VAR] landing diagnostics:",diagnostic,flush=True)
            print("[VAR] IN/OUT:",result["meta"]["landing_estimate_counts"],flush=True)
            gap_audit=result["bounce_v81"].get("gap_audit",{})
            print("[VAR] timed gap:",{k:v for k,v in gap_audit.items() if k.startswith("timed_")},flush=True)
            for row in geometry["rows"][:20]:
                print("[VAR] frame",row["frame"],"source",row["source"],"proxy",row["proxy_status"],
                    "snapshot",row["snapshot_frame"],"geometry",row["geometry"]["geometric_status"],
                    row["geometry"]["reason"],"bands",row["sensitivity"],
                    "code",row.get("diagnostic_binary_code"),
                    "half",row["geometry"].get("court_half"),"recovery",row.get("recovery_reason"),"extra_margin",row.get("extra_margin_px"),
                    "outer",row.get("outer_measurement"),flush=True)
            if len(geometry["rows"])>20:print("[VAR] remaining rows omitted:",len(geometry["rows"])-20,flush=True)
            # Retained proposals are not certified ground contacts. Never let
            # their internal UNKNOWN or legacy verdict escape as an actual call.
            for e in events:
                for key in ("verdict","spatial_verdict","final","candidate"):e.pop(key,None)
        # Publish cleaned ball coordinates on the original per-frame time grid.
        final_ball = {point['f']: point for point in result.get('display_ball',result['ball'])}
        call_frames={}
        # Replay annotations and the public landing list use the same calls.
        # The legacy event list has intentionally had its verdicts stripped.
        display_events=landing_estimates if binary_upload else events
        for event in display_events:
            if event['type']=='bounce' and event.get('ground_contact') in ('confirmed','estimated') and event.get('verdict'):
                anchor=round(event.get('ground_frame',event['frame']))
                display={'verdict':event['verdict'],'estimated':bool(event.get('needs_review')) or event.get('line_call_confidence')=='estimated','ground_confirmed':event.get('ground_contact')=='confirmed','ground_estimated':event.get('ground_contact')=='estimated' or bool(event.get('fault')),
                         'frame':anchor,'t':event.get('ground_time',event['t'])}
                for frame_number in range(anchor,anchor+max(2,round(result['meta']['fps']*.4))):
                    call_frames[frame_number]=display
        # Final V8.2 may revise earlier calls and tracks; do not mutate the
        # dictionaries already published to the live file player.
        annotations=[dict(a) for a in annotations]
        for annotation in annotations:
            point = final_ball.get(annotation['frame'])
            annotation['line_call']=call_frames.get(annotation['frame'])
            annotation['ball'] = [point['x'], point['y']] if point and point['state'] in ('det','interp') else None
            annotation['ball_state'] = point['state'] if point else None
            annotation['ball_seg'] = point['seg'] if point else None
            annotation.pop('_display_gap_pixel',None)
            annotation.pop('_acquired_ball',None)
            annotation.update(ring_fields(point,result.get('display_gap_pixels',{}).get(annotation['frame'])))
            annotation['ball_bracketed'] = bool(point and point['state']=='interp')
            # The final replay uses stored detections, not a live label snapshot.
            persons = result['players'].get(annotation['frame'], [])
            annotation['players'] = [
                {'bbox': person['bbox'], 'id': label_history[person['id']],
                 'team': _team_for_player(label_history[person['id']], mode),
                 'track_id':person.get('detector_track_id',person['id']),
                 'state':person.get('state','det'),'image_supported':person.get('image_supported',False),
                 }
                for person in persons if person['id'] in label_history
            ]
        duration = result["meta"]["n_frames_processed"] / result["meta"]["fps"]
        # Review keeps positions/boxes, not full pose arrays or the ball trace.
        review_players={frame:[{k:v for k,v in p.items() if k in
            ('id','bbox','state','court_xy','scene_xy','conf')} for p in people]
            for frame,people in result['players'].items()}
        review_analysis={'meta':result['meta'],'players':review_players,
                         'events':result['events'],'court_projections':result.get('court_projections',{})}
        _update_job(
            job_id,
            state="completed",
            stage="Hoàn tất phân tích",
            progress=100,
            processed_frames=result["meta"]["n_frames_processed"],
            processed_seconds=round(duration,2),
            ready_through=round(duration,3),
            _annotations=annotations,_ready_annotation_count=len(annotations),ready_frames=len(annotations),
            result={
                "video_name": original_name,
                "camera": result['meta'].get('cam',camera if camera!='auto' else 'side'),
                "mode": mode,
                "meta": result["meta"],
                "summary": {
                    "duration_seconds": round(duration, 2),
                    "total_bounces": len(landing_estimates) if binary_upload else len(bounces),
                    "measured_ball_frames":sum(p.get("state")=="det" for p in result["ball"]),
                    "interpolated_ball_frames":sum(p.get("state")=="interp" for p in result["ball"]),
                    "players": players,
                },
                "heatmap": heatmap,
                "heatmap_space": ('court_meters' if result['meta']['calibrated'] else 'normalized_court') if heatmap else 'unavailable',
                "events": events,
                **({"bounce_funnel":{"raw":result.get("bounce_diagnostic_raw",{}),"path":result["ball"],
                    "events":[e for e in live_counts.event_log if e.get("verdict") in ("IN","OUT")],
                    "ground_candidates":live_counts.settled_ground_candidates,
                    "final_calls":landing_estimates,"rejections":dict(live_counts.bounce_rejections),
                    "recovery":result.get("bounce_recovery_stats",{})}} if buffered else {}),
                **({"landing_estimates":landing_estimates,"trajectory_exits":trajectory_exits,
                    "contact_markers":contact_markers,"court_projections":result.get('court_projections',{})} if binary_upload else {}),
                "annotations": annotations,
            },
            _analysis=review_analysis,
            _labels=label_history,
        )
        with _jobs_lock:
            _job_frames.pop(job_id, None)
    except AnalysisCancelled:
        with _jobs_lock:_job_frames.pop(job_id,None)
        _update_job(job_id,state='cancelled',stage='Đã hủy phân tích',_annotations=[],_events=[],live_events=[],live_line_calls=[])
    except Exception as exc:
        with _jobs_lock:
            _job_frames.pop(job_id, None)
            token=_jobs[job_id].get('_cancel_event')
            cancelled=token is not None and token.is_set()
        if cancelled:
            _update_job(job_id,state='cancelled',stage='Đã hủy phân tích',_annotations=[],_events=[],live_events=[],live_line_calls=[])
        else:
            _update_job(job_id, state="failed", stage="Phân tích thất bại", error=str(exc))
            raise
    finally:
        video_path.unlink(missing_ok=True)


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok", "analysis_queue_protocol": 1}


async def _dispatch_uploaded_analysis(job_id,video_path,*args):
    from pickvar.model_pool import shared_models
    def run():
        with shared_models():_run_analysis(job_id,video_path,*args)
    with _jobs_lock:
        if _jobs[job_id]['state']=='cancelled':
            video_path.unlink(missing_ok=True);return
        future=_live_executor.submit(run)
        _jobs[job_id]['_future']=future
    try:
        await asyncio.wrap_future(future)
    except asyncio.CancelledError:
        with _jobs_lock:_cancel_job_locked(_jobs[job_id])
        if future.cancelled():video_path.unlink(missing_ok=True)


@app.post("/api/analyze", status_code=202)
async def upload_video(
    background_tasks: BackgroundTasks,
    camera: str = "side",
    mode: str = "doubles",
    video: UploadFile = File(...),
    client_id: str | None = None,
    client_sequence: int = 0,
    buffered: bool = False,
) -> dict:
    cfg = load_config()
    if camera not in ('side', 'auto'):
        raise HTTPException(status_code=422, detail=f"Camera không hợp lệ: {camera}")
    if mode not in ("singles", "doubles"):
        raise HTTPException(status_code=422, detail=f"Chế độ thi đấu không hợp lệ: {mode}")
    original_name = Path(video.filename or "").name
    extension = Path(original_name).suffix.lower()
    if extension not in VIDEO_EXTS:
        raise HTTPException(status_code=415, detail="Định dạng video chưa được hỗ trợ.")

    if client_id is not None:
        if not 8<=len(client_id)<=96 or not all(c.isalnum() or c in '-_' for c in client_id) or client_sequence<=0:
            raise HTTPException(status_code=422,detail='Phiên phân tích không hợp lệ.')
        with _jobs_lock:
            latest=_client_sequences.get(client_id,0)
            if client_sequence>latest:
                _client_sequences[client_id]=client_sequence
                for previous in _jobs.values():
                    if previous.get('client_id')==client_id:_cancel_job_locked(previous)

    job_id = uuid.uuid4().hex
    tmp_dir = Path(tempfile.gettempdir()) / "pickvar_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    video_path = tmp_dir / f"web_{job_id}_{sanitize(Path(original_name).stem)}{extension}"
    try:
        size = 0
        with video_path.open("wb") as target:
            while chunk := await video.read(1024 * 1024):
                target.write(chunk)
                size += len(chunk)
        if size == 0:
            raise HTTPException(status_code=422, detail="Video tải lên đang trống.")
    except Exception:
        video_path.unlink(missing_ok=True)
        raise
    finally:
        await video.close()

    with _jobs_lock:
        stale=client_id is not None and client_sequence<_client_sequences.get(client_id,0)
        _jobs[job_id] = {
            "id": job_id,
            "state": "queued",
            "stage": "Đang chờ xử lý",
            "progress": 0,
            "video_name": original_name,
            "camera": camera,
            "mode": mode,
            "_annotations": [],
            "buffered":buffered,"_ready_annotation_count":0,
            "client_id":client_id,"client_sequence":client_sequence,
            "queued_at":time.time(),"_cancel_event":threading.Event(),"_video_path":video_path,
        }
        if stale:_cancel_job_locked(_jobs[job_id])
    if buffered:
        background_tasks.add_task(_dispatch_uploaded_analysis, job_id, video_path, camera, original_name, mode, True)
    else:
        background_tasks.add_task(_dispatch_uploaded_analysis, job_id, video_path, camera, original_name, mode)
    return {"id": job_id, "state": "cancelled" if stale else "queued"}


@app.delete('/api/analyze/{job_id}')
async def cancel_analysis(job_id: str) -> dict:
    with _jobs_lock:
        job=_jobs.get(job_id)
        if job is None:raise HTTPException(status_code=404,detail='Không tìm thấy phiên phân tích.')
        _cancel_job_locked(job)
        return dict(id=job_id,state=job['state'])


@app.get("/api/analyze/{job_id}")
def get_analysis(job_id: str, since: int = 0, events_since: int = 0) -> dict:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên phân tích.")
        data = {k: v for k, v in job.items() if not k.startswith('_')}
        if job['state']=='queued':
            active=[j for j in _jobs.values() if j['state'] in ('processing','cancelling')]
            queued=[j['id'] for j in _jobs.values() if j['state']=='queued']
            data['queue_position']=queued.index(job_id)+1
            data['waiting_seconds']=round(time.time()-job.get('queued_at',time.time()))
            data['stage']='Đang dừng tác vụ trước để chuyển video' if active and all(j['state']=='cancelling' for j in active) else f"Đang chờ bộ xử lý · vị trí {data['queue_position']}"
        ann = job.get("_annotations", [])
        count=min(len(ann),job.get("_ready_annotation_count",0)) if job.get("buffered") and job["state"]!="completed" else len(ann)
        data["annotations_delta"] = ann[max(0,since):count]
        data["annotations_total"] = count
        events=job.get("_events",[])
        data["events_delta"]=events[max(0,events_since):]
        data["events_total"]=len(events)
        return data


@app.get("/api/analyze/{job_id}/frame")
def get_live_frame(job_id: str) -> Response:
    with _jobs_lock:
        if job_id not in _jobs:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên phân tích.")
        frame = _job_frames.get(job_id)
        if frame is None:
            raise HTTPException(status_code=404, detail="Chưa có khung hình phân tích.")
    return Response(
        content=frame,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


class BounceReview(BaseModel):
    frame: float
    action: Literal['confirm','reject']
    image_xy: tuple[float,float] | None = None
    time: float | None = None
    shot_kind: Literal['unknown','rally','serve'] = 'unknown'
    target_half: Literal['near','far'] | None = None
    target_column: Literal['left','right'] | None = None


def _refresh_adjudication(job,changed_times=()):
    raw=job['_analysis'];fps=raw['meta']['fps']
    raw['events']=[dict(e,shot_kind='rally') for e in raw['events'] if e['type']=='bounce']
    raw['events']=apply_near_half_calls(raw['events'],raw['players'],raw.get('court_projections',{}),fps,load_config(),automatic=True)
    if load_config()['analyze']['court'].get('strict_var', False):
        from pickvar.adjudication import strict_candidate
        raw['events']=[strict_candidate(e) if e['type']=='bounce' else e for e in raw['events']]
    _,events,_=_player_summary(raw,job['mode'],job.get('_labels') or None)
    result=job['result'];result['events']=events
    result['summary']['total_bounces']=sum(e['type']=='bounce' and e.get('ground_contact')=='confirmed' for e in events)
    for annotation in result['annotations']:annotation['line_call']=None
    index={a['frame']:a for a in result['annotations']}
    for event in events:
        if event['type']!='bounce' or event.get('ground_contact') not in ('confirmed','estimated') or not event.get('verdict'):continue
        anchor=round(event.get('ground_frame',event['frame']))
        for f in range(anchor,anchor+max(2,round(fps*.4))):
            if f in index:index[f]['line_call']={'verdict':event['verdict'],'estimated':True,'ground_confirmed':event.get('ground_contact')=='confirmed','ground_estimated':event.get('ground_contact')=='estimated' or bool(event.get('fault')),'frame':anchor,'t':event.get('ground_time',event['t'])}


def _adjudication_response(result):
    # Do not resend every video-frame annotation for a one-point correction.
    return {'result':{key:result[key] for key in ('events','summary')}}


@app.post('/api/analyze/{job_id}/bounce-review')
def review_bounce(job_id: str,review: BounceReview):
    with _jobs_lock:
        job=_jobs.get(job_id)
        if job is None:raise HTTPException(404,'Không tìm thấy phiên phân tích.')
        if job.get('state')!='completed' or '_analysis' not in job:raise HTTPException(409,'Chờ phân tích hoàn tất trước khi xác nhận.')
        raw=job['_analysis']
        if raw['meta'].get('binary_upload'):
            raise HTTPException(409,'Chế độ một camera chỉ cung cấp kết quả ước lượng; chưa hỗ trợ sửa phán quyết qua API cũ.')
        first_frame=raw['meta'].get('first_frame',0)
        if not math.isfinite(review.frame) or not first_frame<=review.frame<first_frame+raw['meta']['n_frames_processed']:
            raise HTTPException(422,'Thời điểm không hợp lệ.')
        event=next((e for e in raw['events'] if e['type']=='bounce' and abs(e['frame_exact']-review.frame)<.51),None)
        created=event is None
        if created:
            if review.action!='confirm':raise HTTPException(404,'Không tìm thấy tình huống bóng này.')
            if not math.isfinite(review.frame):raise HTTPException(422,'Thời điểm không hợp lệ.')
            event={'type':'bounce','frame':round(review.frame),'frame_exact':review.frame,
                   't':review.frame/raw['meta']['fps'],'source':'user_review','confidence':'high'}
        old_time=event['t']
        if review.action=='confirm':
            if review.image_xy is None:raise HTTPException(422,'Chọn điểm bóng chạm sàn trên video.')
            x,y=review.image_xy
            if not (math.isfinite(x) and math.isfinite(y) and 0<=x<raw['meta']['width'] and 0<=y<raw['meta']['height']):
                raise HTTPException(422,'Điểm chạm không hợp lệ.')
            if review.time is not None:
                annotations=job['result']['annotations']
                times=[a.get('time',a['frame']/raw['meta']['fps']) for a in annotations]
                end=times[-1]+1/raw['meta']['fps'] if times else (first_frame+raw['meta']['n_frames_processed'])/raw['meta']['fps']
                begin=times[0] if times else first_frame/raw['meta']['fps']
                if not math.isfinite(review.time) or not begin<=review.time<end:raise HTTPException(422,'Thời điểm không hợp lệ.')
                index=bisect.bisect_right(times,review.time+1e-5)-1
                selected=annotations[index] if index>=0 else None
                frame=selected['frame'] if selected is not None else math.floor(review.time*raw['meta']['fps']+1e-5)
                stamp=times[index] if index>=0 else frame/raw['meta']['fps']
                event.update(t=stamp,frame=frame,frame_exact=float(frame))
            event.update(image_xy=[x,y],ground_contact='confirmed',ground_evidence='user_confirmed',
                         ground_frame=event['frame'],ground_time=event['t'],
                         shot_kind=review.shot_kind,target_half=review.target_half,target_column=review.target_column,
                         phase_confirmed=review.shot_kind=='rally')
            if created:raw['events'].append(event)
        else:
            event.update(ground_contact='rejected',ground_evidence='user_rejected')
            event.pop('verdict',None)
        _refresh_adjudication(job,(old_time,event['t']))
        return _adjudication_response(job['result'])




@app.websocket('/api/live')
async def live_frames(websocket: WebSocket):
    """One acknowledged frame at a time; never accepts/scans a whole video."""
    from pickvar.streaming import FrameStreamAnalyzer,decode_frame_packet
    await websocket.accept()
    try:
        init=await websocket.receive_json()
        camera=init.get('camera','side');mode=init.get('mode','doubles')
        if camera not in ('auto','side') or mode not in ('singles','doubles'):
            await websocket.send_json(dict(type='error',message='Góc quay/chế độ không hợp lệ.'))
            await websocket.close(code=1008);return
        def labels(people,shape,mode,previous,active):
            return _assign_player_labels(_player_tracks({'players':people}),False,shape[0],mode,shape[1],active_ids=active,previous_labels=previous)
        cfg=load_config()
        # Uploaded match videos keep the full-court scope of offline review.
        # Physical camera sessions retain the configured live scope.
        # Fast live profile only. The offline V8.2 job keeps its original sizes.
        acfg=cfg['analyze']
        acfg.update(side_court_scope='full',stream_multi_ball=bool(acfg.get('live_multi_ball',True)),stream_realtime=bool(acfg.get('live_fast_search',False)),stream_ball_without_court=True,ball_conf=float(acfg.get('live_ball_conf',.05)),
                    ball_imgsz=int(acfg.get('live_ball_imgsz',1536)),
                    ball_tile_imgsz=int(acfg.get('live_ball_tile_imgsz',960)),
                    pose_imgsz=int(acfg.get('live_pose_imgsz',960)),
                    stream_pose_interval_s=float(acfg.get('live_pose_interval_s',.35)),
                    stream_court_interval_s=float(acfg.get('live_court_interval_s',.5)),
                    stream_full_ball_interval_s=float(acfg.get('live_full_ball_interval_s',.25)))
        ball_cfg=copy.deepcopy(cfg);ball_cfg['analyze']['stream_lane']='ball'
        scene_cfg=copy.deepcopy(cfg);scene_cfg['analyze']['stream_lane']='scene'
        scene_cfg['analyze']['stream_summary_interval_s']=.15
        session=FrameStreamAnalyzer(ball_cfg,camera,mode,LiveEventSummary,labels)
        scene=FrameStreamAnalyzer(scene_cfg,camera,mode,LiveEventSummary,labels)
        send_lock=asyncio.Lock();scene_ready=asyncio.Event()
        pending=None;context=None;current_epoch=None;last_snapshot=None;last_snapshot_epoch=None
        async def send(data):
            async with send_lock:await websocket.send_json(data)
        async def scene_worker():
            nonlocal pending,context,last_snapshot,last_snapshot_epoch
            loop=asyncio.get_running_loop();last_scene_start=None
            while True:
                await scene_ready.wait()
                if last_scene_start is not None:
                    await asyncio.sleep(max(0.,float(acfg.get('live_scene_interval_s',.10))-(time.perf_counter()-last_scene_start)))
                scene_ready.clear();last_scene_start=time.perf_counter()
                work=pending;pending=None
                if work is None:continue
                header,frame=work
                try:
                    result=await loop.run_in_executor(_scene_executor,partial(scene.process,header,frame))
                    if header['epoch']!=current_epoch:continue
                    context=result.pop('_scene_context',None)
                    result['type']='scene_result';result['lane']='scene'
                    result.pop('ball_diagnostics',None)
                    annotation=result.get('annotation',{})
                    for key in list(annotation):
                        if key.startswith('ball') or key=='live_v2':annotation.pop(key)
                    now=time.perf_counter()
                    if last_snapshot_epoch==current_epoch and last_snapshot is not None and now-last_snapshot<1.:
                        result.pop('snapshot',None)
                    else:last_snapshot=now;last_snapshot_epoch=current_epoch
                    await send(result)
                except Exception as error:
                    await send(dict(type='scene_error',epoch=header['epoch'],message=str(error)))
        worker=asyncio.create_task(scene_worker())
        try:
            await send(dict(type='ready',transport='frames',id=uuid.uuid4().hex,split_lanes=True))
            while True:
                message=await websocket.receive()
                if message['type']=='websocket.disconnect':break
                if message.get('bytes') is None:continue
                try:
                    header,frame=await run_in_threadpool(decode_frame_packet,message['bytes'])
                    current_epoch=header['epoch']
                    header['_scene_context']=context if context and context.get('epoch')==current_epoch else None
                    result=await run_in_threadpool(session.process,header,frame)
                    packet=result.pop('_scene_packet',None)
                    result.pop('_scene_context',None)
                    await send(result)
                    if packet is not None and not result.get('ignored'):
                        pending=(dict(header,_ball_packet=packet),frame)
                        scene_ready.set()
                except ValueError as error:
                    await send(dict(type='error',message=str(error)))
        finally:
            worker.cancel()
            try:await worker
            except asyncio.CancelledError:pass
    except WebSocketDisconnect:
        pass
    except Exception as error:
        try:await websocket.send_json(dict(type='error',message=f'Nhận diện trực tiếp bị gián đoạn: {error}'))
        except (RuntimeError,WebSocketDisconnect):pass
