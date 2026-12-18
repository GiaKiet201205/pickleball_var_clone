"""Pipeline phân tích 1 video: phát hiện bóng -> Kalman -> pose -> sự kiện bóng chạm sân."""
from __future__ import annotations
import os
import time
from collections import defaultdict, Counter
from pathlib import Path

import cv2
import numpy as np

from .config import ROOT, resolve
from .calibration_registry import find_calibration
from .court import COURT_L, COURT_W, CourtHomography
from .detectors import BallDetector, PoseTracker
from .events import compute_events
from .near_court import NearCourtTracker, apply_near_half_calls
from .tracker import BallTracker, finalize_track
from .video_io import video_info
from .frame_cache import ExactFrameCache
from .frame_clock import FileFrameClock
from .ball_pixels import ball_pixel_measurement
from .camera_view import resolve_camera
from .primary_view import PrimaryViewGate,restrict_events_to_scenes
from .ground_contact import verify_ground_contacts,ball_shadow,ball_blur_axis,shadow_landings
from .automatic_calls import estimate_floor_contacts,consolidate_floor_contacts,fitted_side_landings


def _add_court_feet(persons, H, max_per_side: int = 2, view="side"):
    if H is None:
        return persons

    near_side, far_side = [], []
    for p in persons:
        ank = []
        for idx in (15, 16):
            x, y, c = p["kpts"][idx]
            ank.append(H.image_to_court([[x, y]])[0].tolist() if c >= 0.3 else None)
        p["ankles_court"] = ank
        valid = [a for a in ank if a is not None]

        # Nếu mắt cá chân bị lưới che -> fallback sang điểm giữa cạnh dưới bbox
        if not valid:
            x1, y1, x2, y2 = p["bbox"]
            y = (y1 + y2) / 2 if view == "topdown" else y2
            fb = H.image_to_court([[(x1 + x2) / 2, y]])[0].tolist()
            if all(float('-inf') < value < float('inf') for value in fb):
                valid = [fb]

        if not valid:
            continue  # Loại bỏ người không có vị trí hợp lệ trên sân

        mx = sum(a[0] for a in valid) / len(valid)
        my = sum(a[1] for a in valid) / len(valid)
        p["court_xy"] = [mx, my]
        margin_x, margin_y = (3.0, 4.5) if view == 'topdown' else (1.5, 3.0)
        if not (-margin_x <= mx <= COURT_W + margin_x and -margin_y <= my <= COURT_L + margin_y):
            continue  # Loại bỏ khán giả / trọng tài đứng ngoài sân

        score = (p.get('state') != 'pred', p.get('conf', 1.0))
        (near_side if my < COURT_L / 2 else far_side).append((score, p))

    near_side.sort(key=lambda t: t[0], reverse=True)
    far_side.sort(key=lambda t: t[0], reverse=True)
    if view == 'topdown':
        # A player can chase a ball around the net into the other image half.
        # Team membership must not impose a per-half visibility quota.
        candidates = sorted(near_side + far_side, key=lambda t: t[0], reverse=True)
        return [p for _, p in candidates[:max_per_side * 2]]
    return [p for _, p in near_side[:max_per_side]] + [p for _, p in far_side[:max_per_side]]


def _write_live_preview(frame, ball, persons, f, n, preview_path: Path, history=()):
    vis = frame.copy()
    for p in persons:
        x1, y1, x2, y2 = [int(v) for v in p["bbox"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(vis, f"ID {p['id']}", (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
    if ball and ball.get('state') == 'det':
        from .viz import draw_ball_trail
        draw_ball_trail(vis,history)
    cv2.putText(vis, f"Frame {f}/{n}", (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = preview_path.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    os.replace(tmp, preview_path)


def analyze_camera(video, cam, cfg, calib_path=None, ball_model=None, use_pose=True,
                   max_frames=0, device=None, progress=None, on_frame=None,start_frame=0,check_cancelled=None) -> dict:
    check=check_cancelled or (lambda:None)
    check()
    started = time.perf_counter()
    timing = defaultdict(float)
    observations = Counter()
    video = Path(video)
    acfg = cfg["analyze"]
    ball_backend = acfg.get("ball_tracking_backend", "legacy")
    if ball_backend not in {"legacy", "v2"}:
        raise ValueError("ball_tracking_backend must be legacy or v2")
    use_v2 = ball_backend == "v2"
    v2_detections, v2_courts, v2_times = {}, {}, {}
    device = device if device is not None else acfg.get('device') or None
    import torch
    if device == 'cpu' or not torch.cuda.is_available():
        torch.set_num_threads(max(1, int(acfg.get('cpu_threads', 4))))
    requested_cam=cam
    if set(cfg["cameras"]) == {"side"}:
        if cam not in ("side", "auto"):
            raise ValueError("Only the Side camera is supported.")
        cam = "side"
        view_selection = {"requested": requested_cam, "effective": cam,
                          "corrected": requested_cam != cam, "evidence": "side_only"}
    elif video.is_file() and (cam=='auto' or acfg.get('auto_camera_view',True)):
        cam,view_selection=resolve_camera(video,cam)
    else:
        cam=cam if cam in cfg['cameras'] else 'side'
        view_selection={'requested':requested_cam,'effective':cam,'corrected':False,
                        'evidence':'manual' if requested_cam!='auto' else 'unresolved'}
    view = cfg["cameras"][cam]["view"]
    info = video_info(video)
    fps = info["fps"]
    fast_buffer=bool(acfg.get('buffered_fast',False))
    if fast_buffer:
        # Six pose refreshes per source second; never skip ball frames.
        acfg['pose_stride']=max(1,round(fps/6))
    start_frame=max(0,int(start_frame))
    info['camera_selection']=view_selection
    info['effective_camera']=cam
    H = None
    calib_path_explicit = calib_path is not None
    calib_path = Path(calib_path) if calib_path else resolve(cfg["paths"]["calibration"]) / f"{cam}.json"
    if not calib_path_explicit:
        matching = find_calibration(video, cam, [info['width'],info['height']], resolve(cfg['paths']['calibration']))
        if matching is not None:
            calib_path, calib_path_explicit = matching, True
    # An upload is a new scene, even if its resolution matches a saved camera.
    # The API disables implicit calibration reuse; an explicit path remains trusted.
    if calib_path.exists() and (acfg.get('reuse_calibration', False) or calib_path_explicit):
        H = CourtHomography.load(calib_path)
    else:
        if acfg.get('automatic_near_court', True):
            scope='nửa sân gần' if view=='side' and acfg.get('side_court_scope','near')=='near' else 'toàn sân'
            print(f"[!] Chưa có hiệu chuẩn thủ công cho '{cam}' -> tự ước tính IN/OUT {scope} khi đọc rõ vạch và điểm nảy.")
        else:
            print(f"[!] Video chưa có hiệu chuẩn được xác nhận cho '{cam}' -> nhận diện người vẫn chạy, không phán quyết IN/OUT.")

    check()
    selected_ball_model=acfg["ball_model"]
    side_model=resolve(acfg.get("side_ball_model","models/ball_side_primary.pt"))
    if view=="side" and acfg.get("prefer_side_ball_model",False) and side_model.is_file():selected_ball_model=str(side_model)
    detector = BallDetector(resolve(ball_model or selected_ball_model), acfg["ball_imgsz"], acfg["ball_conf"], device, allow_generic=acfg.get("allow_generic_ball_model",False))
    detector.configure_ball_search(acfg)
    if view=='side' and acfg.get("ball_side_recovery",False):
        from .side_ball import SideBallRecovery
        detector.side_recovery=SideBallRecovery()
    print(f"[{cam}] {detector.note}")
    if acfg.get('ball_background_filter', True):
        detector.prepare_video(video, max_frames=max_frames)
    check()
    tracker = BallTracker(**dict(acfg["tracker"],far_acquire=fast_buffer and acfg.get("buffered_far_roi",True)))
    tracker.set_frame_size(info["width"],info["height"])
    pose = PoseTracker(
        acfg["pose_model"], acfg["pose_imgsz"], acfg["pose_conf"], device,
        view=view, **acfg.get("player", {}),
    ) if use_pose else None
    from .player_identity import PlayerIdentity
    identity=PlayerIdentity('singles' if acfg.get('player',{}).get('player_count',4)==2 else 'doubles') if pose else None
    info['stable_player_ids']=identity is not None
    if pose and view == 'side' and not acfg.get('side_primary_view_only',True):
        if start_frame:pose.prepare_video(video,start_frame=start_frame,max_frames=max_frames)
        else:pose.prepare_video(video, max_frames=max_frames)
    if pose and acfg.get('player', {}).get('background_recovery', True):
        from .player_recovery import CourtForeground
        pose.foreground = CourtForeground.from_video(video, max_frames=max_frames)

    check()
    preview_path = resolve(cfg["paths"]["outputs"]) / f"_live_{cam}.jpg"
    cap = cv2.VideoCapture(str(video))
    n = info["n_frames"] if not max_frames else min(start_frame+max_frames, info["n_frames"])
    if start_frame:cap.set(cv2.CAP_PROP_POS_FRAMES,start_frame)
    raw, players, last_persons, f = [], {}, [], start_frame
    v81_enabled = bool(acfg.get("bounce_v81_experimental", False))
    v82_enabled = bool(acfg.get("bounce_v82_experimental", False))
    if v82_enabled and not v81_enabled:
        cap.release()
        raise ValueError("Experimental Bounce V8.2 requires V8.1 review-only mode")
    if v81_enabled and (view != "side" or not use_pose):
        cap.release()
        raise ValueError("Experimental Bounce V8.1 requires Side and pose enabled")
    backfill_enabled=bool(acfg.get("track_backfill_experimental",False))
    if backfill_enabled and not v81_enabled:
        cap.release()
        raise ValueError("Experimental track backfill requires Bounce V8.1 review-only mode")
    backfill_times={}
    v81_raw, v81_court = {}, {}
    paint_enabled = bool(acfg.get("near_paint_experimental", False))
    paint_hybrid = bool(acfg.get("near_paint_hybrid_experimental", False))
    if paint_hybrid and not paint_enabled:
        raise ValueError("Hybrid paint requires experimental near paint")
    if paint_enabled and (view != "side" or not v81_enabled or not acfg.get("automatic_near_court",True)):
        cap.release()
        raise ValueError("Near paint experiment requires Side, automatic court and Bounce V8.1")
    contact_enabled = bool(acfg.get("contact_proxy_experimental",False))
    if contact_enabled and not paint_enabled:
        cap.release()
        raise ValueError("Contact proxy requires experimental near paint and Bounce V8.1")
    full_geometry_enabled=bool(acfg.get("full_court_geometry_experimental",False))
    if full_geometry_enabled and not contact_enabled:
        cap.release()
        raise ValueError("Full-court geometry requires the existing contact proxy experiment")
    paint_current,paint_refresh_frame,paint_scene=None,None,None
    paint_history={}
    if paint_enabled:
        if paint_hybrid:
            from .near_paint_hybrid import hybrid_snapshot as experimental_snapshot
        else:
            from .near_paint import experimental_snapshot
    ground_observations={}
    motion_observations={}
    primary=PrimaryViewGate(fps,view,background_hold=acfg.get('court_background_hold',False)) if view=='side' and acfg.get('side_primary_view_only',True) else None
    analysis_spans=[];skipped_frames=0
    frame_clock=FileFrameClock(fps,start_frame)
    frame_ball_sizes={}
    display_gap_pixels={}
    acquired_display={}
    # All measurements are keyed by source frame, never by the last detector call.
    previous_small = None
    local_scene = 0
    frame_cache=ExactFrameCache() if acfg.get("reuse_identical_frames",True) else None
    cached_dets=[];pose_unique=None
    near = NearCourtTracker(fps,H,view,full_court=(view!='side' or acfg.get('side_court_scope','near')=='full'),stabilize=acfg.get('side_court_stabilize',False),background_hold=acfg.get('court_background_hold',False),paint_refine=acfg.get('buffered_court_refine',False)) if acfg.get('automatic_near_court',True) else None
    if near is not None and near.stabilize and primary is not None:
        near.interval=primary.interval
    aux = acfg.get('aicheckvar', {}) if view == 'side' else {}
    if primary is not None:
        primary.aux_court = aux.get('court', False)
    if pose is not None:
        pose.aux_pose = aux.get('pose', False)
    last_full_court=-10**9
    last_person_recovery=-10**9
    gap_recovery=None
    if fast_buffer and view=='side' and acfg.get('buffered_bounce_recovery',True):
        from .bounce_gap_recovery import BounceGapRecovery
        gap_recovery=BounceGapRecovery(fps,max_gap=5,
            extra_per_second=acfg.get('buffered_gap_budget_s',8),
            imgsz=acfg.get('buffered_gap_imgsz',640),min_conf=acfg.get('buffered_gap_conf',.025),
            context_px=acfg.get('buffered_gap_context_px',512))
    # Only a handful of recently predicted observations can be replaced.
    recent_raw_indices={}
    contact_guard=None
    if fast_buffer and view=='side' and pose is not None and acfg.get('buffered_contact_pose',True):
        from .buffered_contact_guard import BufferedContactGuard
        contact_guard=BufferedContactGuard(video,pose.pose_model,fps,info['width'],info['height'],
            device=device,imgsz=acfg.get('buffered_contact_pose_imgsz',960),check=check,
            require_exact=acfg.get('buffered_strict_floor',False))
    prefetch = None
    if acfg.get('async_frame_prefetch', True):
        from .frame_prefetch import FramePrefetcher
        prefetch = FramePrefetcher(cap, acfg.get('frame_prefetch_size', 12)).start()
    try:
        while f < n:
            check()
            decode_tick=time.perf_counter()
            if prefetch is not None:
                ok, frame, source_time = prefetch.read(check)
                timing['decode_wait']+=time.perf_counter()-decode_tick
            else:
                ok, frame = cap.read()
                timing['decode']+=time.perf_counter()-decode_tick
                source_time = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000. if ok else 0.
            if not ok:
                break
            info['frame_time'] = frame_clock.time(f,source_time)
            info['recovered_ball_points']=[]
            info['display_gap_pixels']=[]
            info['acquired_display']=[]
            court_tick=time.perf_counter()
            local_court=False
            if fast_buffer and primary is not None and near is not None and near.stabilize:
                # Acquire at 4 Hz; after lock, verify the existing paint at
                # 4 Hz and run global detection at least every 3 source seconds.
                # A camera cut is still checked on EVERY decoded frame.
                due=f-primary.last_check>=primary.interval
                small=cv2.cvtColor(cv2.resize(frame,(64,36)),cv2.COLOR_BGR2GRAY).astype(float)
                delta=np.abs(small-primary.previous) if primary.previous is not None else None
                cut=delta is not None and (delta.mean()>12 and np.percentile(delta,90)>40)
                if due and not cut and primary.accepted and near.current and near._stable_corners is not None and f-last_full_court<max(1,round(fps*3)):
                    from .court_alignment import verify_locked_court
                    from .court_detection import DetectedCourt
                    corners=near._stable_corners.copy()
                    normalized=corners/np.asarray([frame.shape[1],frame.shape[0]])
                    matches_reference=primary.reference is not None and float(np.linalg.norm(normalized-primary.reference,axis=1).mean())<.08
                    if matches_reference and verify_locked_court(frame,corners):
                        previous=primary.detected
                        quality=float(near.current.get('quality',.65))
                        uncertainty=max(8.,float(previous.pixel_uncertainty)) if previous is not None else 8.
                        accepted=primary.update(f,frame,detected=DetectedCourt(corners,quality,{},uncertainty),local_verified=True)
                        local_court=bool(accepted and primary.last_check==f)
                        observations['court_local_checks']+=int(local_court)
                if not local_court:
                    accepted=primary.update(f,frame)
                    if primary.last_check==f:
                        last_full_court=f
                        observations['court_full_checks']+=1
            else:
                accepted=primary.update(f,frame) if primary is not None else True
            info['primary_view']=primary.status() if primary is not None else None
            if primary is not None and primary.changed:
                if gap_recovery is not None:gap_recovery.reset()
                tracker.kf=None;tracker.last_measurement=None;tracker.missed=0;tracker._static.clear();tracker._pending=[];tracker._pending_frame=None
                detector.background=None;detector._static_regions=[];detector.still=None
                if hasattr(detector,'buffered_motion'):detector.buffered_motion.reset()
                if hasattr(detector,'side_recovery'):detector.side_recovery.previous=None
                if identity:identity.reset_motion()
                if frame_cache is not None:frame_cache.previous=None
                pose_unique=None
                if pose:
                    pose.tracker.tracks.clear();pose.tracker.previous_gray=None
                    pose.scene=None;pose._scene_initialized=False;pose._live_external_scene=False
                last_persons=[]
                if near is not None:
                    near.reset_geometry()
            if not accepted:
                if gap_recovery is not None:gap_recovery.reset()
                info['player_sample']=True
                timing['court']+=time.perf_counter()-court_tick
                if paint_enabled:
                    paint_current,paint_refresh_frame,paint_scene=None,None,None
                    paint_history[f]=dict(state="UNAVAILABLE",scene_id=primary.scene_id if primary is not None else local_scene)
                    observations["near_paint_unavailable_frames"]+=1
                skipped_frames+=1
                info.update(ball_ground_observation=None,ball_motion_observation=None)
                if near is not None:
                    near.current=None;near.history[f]=None
                    info.update(near_court=None,near_court_changed=True,near_court_status=near.status())
                if fast_buffer:
                    info['sequential_timing']=dict(timing,paint=timing.get('near_paint',0.))
                    info['sequential_court_checks']={k:observations[k] for k in ('court_local_checks','court_full_checks')}
                if on_frame:on_frame(f,None,[],fps,info,H,frame)
                if progress and f%10==0:progress(f-start_frame,n-start_frame)
                f+=1;continue
            # Batch broadcasts can cut between cameras even without a view gate.
            # Reset flight and court association, never interpolate across cuts.
            if primary is None:
                small=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(64,36)).astype("float32")
                if previous_small is not None and abs(small-previous_small).mean()>25:
                    local_scene+=1
                    tracker.kf=None;tracker.last_measurement=None;tracker.missed=0
                    tracker._static.clear();tracker._pending=[];tracker._pending_frame=None
                    if near is not None:near.reset_geometry()
                    if frame_cache is not None:frame_cache.previous=None
                    detector.background=None;detector._static_regions=[];detector.still=None
                    if hasattr(detector,'buffered_motion'):detector.buffered_motion.reset()
                    if acfg.get("ball_side_recovery",False) and hasattr(detector,"side_recovery"):detector.side_recovery.previous=None
                    if identity:identity.reset_motion()
                    if pose:
                        pose.tracker.tracks.clear();pose.tracker.previous_gray=None
                        pose.scene=None;pose._scene_initialized=False;pose._live_external_scene=False
                    last_persons=[];pose_unique=None
                previous_small=small
            scene_id=primary.scene_id if primary is not None else local_scene
            if analysis_spans and analysis_spans[-1]['scene_id']==scene_id and analysis_spans[-1]['end']==f-1:
                analysis_spans[-1]['end']=f
            else:analysis_spans.append(dict(start=f,end=f,scene_id=scene_id))
            paint_before=timing.get('near_paint',0.)
            if near is not None:
                if primary is not None and primary.last_check==f:
                    projection,changed=near.update(f,frame,detected=primary.detected,local_verified=local_court)
                else:projection,changed=near.update(f,frame)
                info['near_court']=projection
                info['near_court_changed']=changed
                info['near_court_status']=near.status()
                if paint_enabled:
                    tick=time.perf_counter()
                    if paint_scene!=scene_id or projection is None:
                        paint_current,paint_refresh_frame=None,None
                    paint_scene=scene_id
                    if projection is not None and changed and (not fast_buffer or not local_court or paint_refresh_frame is None or f-paint_refresh_frame>=max(1,round(fps))):
                        paint_current,detail=experimental_snapshot(frame,projection)
                        paint_refresh_frame=f
                        observations["near_paint_attempts"]+=1
                        observations["near_paint_successes"]+=int(paint_current is not None)
                        if paint_hybrid:
                            observations["near_paint_method_"+detail["method"].lower()]+=1
                        paint_history[f]=dict(state="REFINED" if paint_current is not None else "FALLBACK",
                                              scene_id=scene_id,detail=detail,projection=paint_current)
                    elif projection is None:
                        paint_history[f]=dict(state="UNAVAILABLE",scene_id=scene_id)
                    elif paint_refresh_frame is None:
                        paint_history[f]=dict(state="FALLBACK",scene_id=scene_id)
                    observations["near_paint_refined_frames" if paint_current is not None else
                                 "near_paint_fallback_frames" if projection is not None else
                                 "near_paint_unavailable_frames"]+=1
                    timing["near_paint"]+=time.perf_counter()-tick
            timing['court']+=max(0.,time.perf_counter()-court_tick-(timing.get('near_paint',0.)-paint_before))
            if pose:
                from .player_scene import PlayerScene,SidePlayerScene
                # Person filtering and line calls must share the current
                # validated view, never the previous camera's pre-pass plane.
                projection=info.get('near_court') if near is not None else None
                corners=projection.get('corners') if projection else None
                if corners is None and primary is not None and primary.reference is not None:
                    corners=primary.reference*[frame.shape[1],frame.shape[0]]
                if corners is not None:
                    pose.scene=(SidePlayerScene if view=='side' else PlayerScene)(corners)
                    pose._scene_initialized=True;pose._live_external_scene=True
                else:pose._live_external_scene=False
            duplicate=frame_cache.update(frame) if frame_cache is not None else False
            tracker.set_frame_size(frame.shape[1],frame.shape[0])
            tracker.set_court_hint(near.current.get("corners") if near is not None and near.current else None)
            if view=='side' and acfg.get("ball_side_recovery",False):
                detector.side_recovery.corners=pose.scene.corners if pose and pose.scene is not None else (near.current['corners'] if near and near.current else None)
                detector.side_recovery.people=last_persons
            tick = time.perf_counter()
            if duplicate:
                dets=list(cached_dets);observations['identical_frames_reused']+=1
            else:
                if fast_buffer:
                    dets=detector.buffered_frame(frame,tracker,force_full=(f%max(1,round(fps*.5))==0 or bool(primary and primary.changed)),
                        corners=near.current.get('corners') if near is not None and near.current else None)
                else:dets = detector(frame)
                stats=getattr(detector,"last_detection_stats",{})
                if isinstance(stats,dict):
                    for k in ("full_candidates","tile_candidates","raw_candidates","filtered_candidates"):
                        observations[k+"_frames"]+=int(stats.get(k,0)>0)
                        observations[k]+=int(stats.get(k,0))
                    observations["tiled_frames"]+=int(stats.get("tiled",False))
                    observations["far_roi_frames"]+=int(stats.get("far_roi",False))
                    observations["far_roi_candidates"]+=int(stats.get("far_roi_candidates",0))
                    observations["static_removed_candidates"]+=int(stats.get("removed_static",0))
                observations["inference_frames"]+=1
                if not fast_buffer and (acfg.get('ball_local_recovery', True) or acfg.get('ball_model_roi_recovery',False)):
                    extra=detector.recover(frame, tracker, dets)
                    observations["local_recovery_frames"]+=int(bool(extra));dets.extend(extra)
                if (not dets and aux.get('ball') and tracker.kf is not None
                        and tracker.missed <= 2 and tracker.last_measurement is not None):
                    x, y, vx, vy = tracker.kf.s
                    if vy > 0 or tracker.missed:
                        observations['aux_ball_attempts'] += 1
                        gate = min(tracker.gate_px, 24 + 1.5 * abs(vy) + 10 * tracker.missed)
                        dets = detector.rescue_missing(frame, (x+vx, y+vy, gate), last_persons)
                        observations['aux_ball_candidates'] += int(bool(dets))
                cached_dets=list(dets)
            timing['ball'] += time.perf_counter()-tick
            if use_v2:
                v2_detections[f] = [tuple(map(float, d)) for d in dets]
                v2_times[f] = info['frame_time']
                # A near-half polygon would incorrectly suppress far-side play.
                if H is not None:
                    v2_courts[f] = H.court_to_image([[0, 0], [COURT_W, 0], [COURT_W, COURT_L], [0, COURT_L]])
                elif near is not None and near.current and near.current.get('corner_scope') == 'full':
                    v2_courts[f] = near.current['corners']
            if v81_enabled:
                v81_raw[f] = [tuple(map(float,d)) for d in dets]
                backfill_times[f]=info["frame_time"]
                v81_court[f] = near.current if near is not None else None
            observations["candidate_frames"]+=int(bool(dets))
            o = tracker.update(f, dets)
            if (fast_buffer or use_v2) and hasattr(detector,'radius_at'):
                sizes=[]
                for x,y,_ in dets:
                    r=detector.radius_at((x,y))
                    if r is not None:sizes.append((x,y,r))
                if sizes:frame_ball_sizes[f]=sizes
            if fast_buffer:
                info['acquired_display']=[]
                for point in tracker.confirmed_prefix:
                    sizes=frame_ball_sizes.get(point['f'],[])
                    if sizes:
                        x,y,r=min(sizes,key=lambda q:(q[0]-point['x'])**2+(q[1]-point['y'])**2)
                        if (x-point['x'])**2+(y-point['y'])**2<=1.:point['radius_px']=r
                    if point.get('radius_px') is not None:
                        acquired_display[point['f']]=point
                        info['acquired_display'].append(point)
            if o and o.get('state')=='det' and hasattr(detector,'radius_at'):
                o['radius_px']=detector.radius_at([o['x'],o['y']])
                if fast_buffer:
                    fit=ball_pixel_measurement(frame,(o['x'],o['y']),o['radius_px'])
                    if fit is not None:
                        o['display_xy']=list(fit[:2]);o['display_radius_px']=fit[2]
            if o and o.get("state")=="pred":observations["predicted_frames"]+=1
            if dets and (not o or o.get("state")!="det"):observations["tracker_unassociated_frames"]+=1
            if near is not None and near.current:observations["court_detected_frames"]+=1
            if o and o.get('state') == 'det':
                observations['ball_measured_frames'] += 1
                if acfg.get('verify_ground_contacts',True):
                    ground_observations[f]=ball_shadow(frame,[o['x'],o['y']])
                    if view=='side':motion_observations[f]=ball_blur_axis(frame,[o['x'],o['y']])
            info['ball_ground_observation']=ground_observations.get(f)
            info['ball_motion_observation']=motion_observations.get(f)
            if gap_recovery is not None:
                tick=time.perf_counter()
                # Preserve radius information on the current measurement before
                # the extra inference overwrites the detector's last-size cache.
                recovered=gap_recovery.observe(f,frame,o,info['frame_time'],scene_id,detector,
                    near.current.get('corners') if near is not None and near.current else None)
                info['display_gap_pixels']=list(gap_recovery.display_pixels)
                for gap in gap_recovery.display_pixels:display_gap_pixels[gap['f']]=gap
                for point,shadow,motion in recovered:
                    k=point['f'];index=recent_raw_indices.get(k)
                    if index is None or raw[index].get('state')!='pred':continue
                    raw[index]=point
                    if v81_enabled:v81_raw.setdefault(k,[]).append((point['x'],point['y'],point['conf']))
                    if use_v2:v2_detections.setdefault(k,[]).append((point['x'],point['y'],point['conf']))
                    if shadow is not None:ground_observations[k]=shadow
                    if motion is not None:motion_observations[k]=motion
                    info['recovered_ball_points'].append(dict(point=point,shadow=shadow,motion=motion))
                timing['ball']+=time.perf_counter()-tick
                info['bounce_recovery_stats']=dict(gap_recovery.stats)
            if o:
                o['t'] = info['frame_time']
                recent_raw_indices[f]=len(raw)
                raw.append(o)
            recent_raw_indices={k:i for k,i in recent_raw_indices.items() if f-k<=6}
            persons = last_persons
            info['player_sample']=False
            if pose and f % acfg["pose_stride"] == 0 and (frame_cache is None or pose_unique!=frame_cache.unique_id):
                tick = time.perf_counter()
                info['player_sample']=True
                if fast_buffer and view=='side':
                    target=getattr(pose,'player_count',4)
                    missing=sum(p.get('state','det')=='det' for p in last_persons)<target
                    recover=bool((primary and primary.changed) or (missing and f-last_person_recovery>=max(1,round(fps*.35))))
                    if recover:
                        persons=_add_court_feet(pose.stream_frame(frame,ball_detections=dets),H,view=view)
                        last_person_recovery=f
                    else:
                        persons=_add_court_feet(pose.realtime_frame(frame,ball_detections=dets),H,view=view)
                else:
                    persons = _add_court_feet(pose(frame, ball_detections=dets), H, view=view)
                if identity:
                    tracked=persons
                    persons=identity.update(frame,tracked,info['frame_time'])
                    accepted_ids={p['detector_track_id'] for p in persons}
                    # An official cannot retain a body-tracker slot merely
                    # because it overlapped a player leaving the court.
                    for person in tracked:
                        if person.get('player_candidate') is False and person['id'] not in accepted_ids:
                            pose.tracker.tracks.pop(person['id'],None)
                timing['players'] += time.perf_counter()-tick
                last_persons = persons
                pose_unique=frame_cache.unique_id if frame_cache is not None else None
            if persons:
                players[f] = persons
            if acfg.get('write_preview', True) and f % 5 == 0:
                _write_live_preview(frame, o, last_persons, f, n, preview_path,raw[-max(3,round(fps*.28)):])
            if on_frame:
                tick = time.perf_counter()
                if fast_buffer:
                    info['sequential_timing']=dict(timing,paint=timing.get('near_paint',0.))
                    info['sequential_court_checks']={k:observations[k] for k in ('court_local_checks','court_full_checks')}
                    info['buffered_contact_guard']=contact_guard
                on_frame(f, o, persons, fps, info, H, frame)
                timing['live_updates'] += time.perf_counter()-tick
            if progress and f % 10 == 0:
                progress(f-start_frame, n-start_frame)
            f += 1
    finally:
        if prefetch is not None:
            prefetch.close()
            timing['decode'] = prefetch.decode_seconds
            observations['prefetched_frames'] = prefetch.frames_decoded
        cap.release()
        if contact_guard is not None:contact_guard.close()
    check()

    v2_events, v2_display = [], []
    if use_v2:
        from .ball_track_v2 import Config as BallConfig, run_pipeline
        tick = time.perf_counter()
        v2_cfg = BallConfig(fps=fps, width=info['width'], **acfg.get('ball_track_v2', {}))
        ball, v2_events, v2_display = run_pipeline(v2_detections, v2_cfg, analysis_spans,
            players, v2_courts, v2_times)
        for point in ball:
            sizes=frame_ball_sizes.get(point['f'],[])
            if sizes:
                x,y,r=min(sizes,key=lambda q:(q[0]-point['x'])**2+(q[1]-point['y'])**2)
                if (x-point['x'])**2+(y-point['y'])**2<=1.:point['radius_px']=r
        # Live visual samples belong to the live track. Re-read evidence for
        # the final selected ball instead of reusing another ball's shadow.
        ground_observations, motion_observations = {}, {}
        timing['ball_track_v2'] += time.perf_counter()-tick
    else:
        ball = finalize_track(raw, acfg["tracker"]["max_interp"], acfg["tracker"]["min_seg_len"])
    backfill_result=None
    if backfill_enabled:
        from .track_backfill import propose_backfill,apply_backfill
        tick=time.perf_counter()
        proposals=propose_backfill(ball,v81_raw,analysis_spans,acfg["tracker"],info["width"],info["height"])
        observations["v4_final_measured_frames"]=sum(p["state"]=="det" for p in ball)
        ball,added=apply_backfill(ball,proposals,backfill_times)
        observations["track_backfill_added"]=len(added)
        backfill_result=dict(version="5-experimental",review_only=True,proposals=proposals,added=added)
        timing["track_backfill"]+=time.perf_counter()-tick
    observations["final_measured_frames"]=sum(p["state"]=="det" for p in ball)
    observations["final_interpolated_frames"]=sum(p["state"]=="interp" for p in ball)
    observations["decoded_frames"]=f-start_frame
    events = restrict_events_to_scenes(v2_events if use_v2 else compute_events(ball, players, H, fps, view, cfg),analysis_spans)
    if acfg.get('verify_ground_contacts',True):
        events=verify_ground_contacts(video,events,ball,players,fps,view,ground_observations)
        events+=restrict_events_to_scenes(shadow_landings(ball,ground_observations,fps),analysis_spans)
    if view=="side":events+=restrict_events_to_scenes(fitted_side_landings(ball,events,players,fps,motion_observations,
        small_ball_recovery=fast_buffer and acfg.get('buffered_strict_floor',False),
        perspective_recovery=fast_buffer and acfg.get('buffered_strict_floor',False),
        image_scale=max(info['width'],info['height'])/1280.),analysis_spans)
    events=consolidate_floor_contacts(estimate_floor_contacts(events,ball,fps,view,players),ball,fps)
    from .contact_localization import refine_bounce_locations
    events=refine_bounce_locations(events,ball,fps,view)
    if near is not None:
        events=apply_near_half_calls(events,players,near.history,fps,cfg,automatic=True,
            image_scale=max(info['width'],info['height'])/1280.)
    if acfg['court'].get('strict_var', False):
        from .adjudication import strict_candidate
        events = [strict_candidate(e) if e['type'] == 'bounce' else e for e in events]
    # Independently validate EOF candidates (including the final guard
    # window). The speculative V8.2/paint pass below remains diagnostic.
    verified_buffered_landings=[]
    strict_floor_rejected=[]
    if fast_buffer and view=='side' and acfg.get('buffered_strict_floor',False):
        from .buffered_floor_evidence import check_buffered_call
        try:
            for e in events:
                if e.get('type')!='bounce' or e.get('verdict') not in ('IN','OUT'):continue
                evidence,reason=check_buffered_call(e,ball,players,fps,max(info['width'],info['height'])/1280.,
                    ground_observations,contact_guard,events,analysis_spans)
                if evidence:
                    verified_buffered_landings.append(dict(e,ground_publication_evidence=evidence,
                        unmeasured_contact=bool(e.get('unmeasured_contact') or evidence=='bounded_gap_rebound')))
                else:
                    observations['strict_floor_'+reason]+=1
                    strict_floor_rejected.append(dict(e,proposal_status='deferred',review_reason=reason))
        finally:
            if contact_guard is not None:contact_guard.close()
    check()
    v81_result = None
    if v81_enabled:
        from .bounce_v81 import analyze_candidates
        tick=time.perf_counter()
        v81_result=analyze_candidates(video,events,ball,v81_raw,analysis_spans,v81_court,
            fps,info['width'],info['height'],pose.pose_model,device,check,gap_experimental=v82_enabled,
            timed_gap_experimental=full_geometry_enabled,
            weak_support_floor=max(float(acfg["ball_conf"]),float(acfg["tracker"].get("min_candidate_conf",0))) if full_geometry_enabled else None,
            weak_anchor_conf=max(float(acfg["ball_conf"]),float(acfg["tracker"].get("acquire_min_conf",.10))),
            occluded_gap_experimental=bool(acfg.get("occluded_bounce_recovery",False)),
            rally_recovery=bool(acfg.get("rally_bounce_recovery",False)))
        timing['bounce_v81'] += time.perf_counter()-tick
        # Only retained proposals enter the experimental event stream. Deferred
        # items stay available for manual review in bounce_v81; no line verdicts.
        events=sorted([e for e in events if e['type']!='bounce']+v81_result['retained'],key=lambda e:e['frame_exact'])
        observations['v81_retained']=len(v81_result['retained'])
        observations['v81_deferred']=len(v81_result['deferred'])
    contact_result=None
    if contact_enabled:
        from .contact_proxy import estimate_contacts
        tick=time.perf_counter()
        contact_result=estimate_contacts(video,v81_result["retained"],ball,detector,info["width"],info["height"],check,
            fps=fps,spans=analysis_spans,recover_fitted=full_geometry_enabled,
            weak_floor=max(float(acfg["ball_conf"]),float(acfg["tracker"].get("min_candidate_conf",0))) if full_geometry_enabled else None,
            anchor_conf=max(float(acfg["ball_conf"]),float(acfg["tracker"].get("acquire_min_conf",.10))))
        timing["contact_proxy"]+=time.perf_counter()-tick
        observations["contact_proxy_frames"]=contact_result["inference_frames"]
        observations["contact_proxy_available"]=sum(r["status"]=="proxy" for r in contact_result["rows"])
        observations["contact_fitted_proxy_available"]=sum(r["status"]=="fitted_proxy" for r in contact_result["rows"])
    full_geometry_result=None;exit_estimates=[]
    if full_geometry_enabled:
        from .paint_geometry import estimate_retained_geometry
        tick=time.perf_counter()
        full_geometry_result=estimate_retained_geometry(video,v81_result["retained"],contact_result["rows"],paint_history,
            dict(width=info["width"],height=info["height"],fps=fps,analysis_spans=analysis_spans),check,
            base_snapshots=near.history if near is not None else None)
        timing["full_court_geometry"]+=time.perf_counter()-tick
        observations["binary_geometry_estimates"]=sum(full_geometry_result["diagnostic_binary_counts"].values())
        from .line_call_extensions import trajectory_exits
        exit_estimates=trajectory_exits(ball,analysis_spans,paint_history,v81_result["retained"],fps,info["width"],info["height"])
        observations["trajectory_exit_estimates"]=len(exit_estimates)
    display_ball=v2_display if use_v2 else ball
    if v81_enabled and not use_v2:
        from .display_track import recover_display_track
        display_ball=recover_display_track(ball,v81_raw,analysis_spans,backfill_times,fps,info['width'],f)
        observations['display_recovered_frames']=len(display_ball)-len(ball)
    if fast_buffer and acquired_display:
        selected={p['f']:p for p in display_ball}
        for k,p in acquired_display.items():
            if k not in selected or selected[k].get('state')=='interp':
                selected[k]=p
        display_ball=[selected[k] for k in sorted(selected)]
    if fast_buffer or use_v2:
        for point in display_ball:
            if point.get('state')!='det' or point.get('radius_px') is not None:continue
            sizes=frame_ball_sizes.get(point['f'],[])
            if sizes:
                x,y,r=min(sizes,key=lambda q:(q[0]-point['x'])**2+(q[1]-point['y'])**2)
                if (x-point['x'])**2+(y-point['y'])**2<=1.:point['radius_px']=r
    elapsed = time.perf_counter()-started
    return {
        "meta": {"cam": cam, "view": view, "video": str(video), "fps": fps, "width": info["width"],
                 "height": info["height"], "n_frames_processed": f-start_frame,'first_frame':start_frame, "calibrated": H is not None,
                 'analysis_spans':analysis_spans,'skipped_alternate_view_frames':skipped_frames,
                 'primary_view_only':primary is not None,'stable_player_ids':identity is not None,
                 'calibration_source': str(calib_path) if H is not None else None,
                 'calibration_fit_rms_cm': H.meta.get('rms_cm') if H is not None else None,
                 "ball_model": detector.note,
                 'ball_tracking_backend':ball_backend,
                 'processing_seconds': round(elapsed, 3), 'processing_fps': round((f-start_frame)/max(elapsed, 1e-6), 2),
                 'timing_seconds': {key: round(value, 3) for key, value in timing.items()},
                 'contact_observations': dict(observations),
                 'camera_selection':view_selection,'requested_camera':requested_cam,
                 'near_court_status':near.status() if near is not None else None},
        "ball": ball, "display_ball": display_ball, "players": players, "events": events,
        "verified_buffered_landings":verified_buffered_landings,
        "strict_floor_rejected":strict_floor_rejected,
        **({'bounce_recovery_stats':dict(gap_recovery.stats),'bounce_diagnostic_raw':v81_raw} if gap_recovery is not None else {}),
        'court_projections':near.history if near is not None else {},
        'display_gap_pixels':display_gap_pixels,
        **({'bounce_v81':v81_result} if v81_result is not None else {}),
        **({'track_backfill':backfill_result} if backfill_result is not None else {}),
        **({'contact_proxy':contact_result} if contact_result is not None else {}),
        **({'full_court_geometry':full_geometry_result,'trajectory_exits':exit_estimates} if full_geometry_result is not None else {}),
        **({'near_paint':dict(version='hybrid-1' if paint_hybrid else '1',review_only=True,reference='paint_center',snapshots=paint_history)} if paint_enabled else {}),
    }
