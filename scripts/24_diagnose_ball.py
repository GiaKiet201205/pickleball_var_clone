"""Compare raw YOLO evidence with the actual batch tracker on the same video."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,time
import cv2
from pickvar.config import load_config,resolve
from pickvar.detectors import BallDetector
from pickvar.pipeline import analyze_camera



def view_report(report, video, mode="tracking", profile="unfiltered"):
    """Play the source video with saved coordinates; never write an MP4."""
    if mode != "raw" and profile not in report.get("pipeline", {}):
        raise SystemExit(f"Không có profile {profile} trong báo cáo.")
    raw = {p["frame"]: p["candidates"] for p in report.get("per_frame", [])}
    track = {p["f"]: p for p in report.get("pipeline", {}).get(profile, {}).get("ball", [])}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"Không mở được video nguồn: {video}")
    n = int(report["decoded_frames"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.
    window = "Ball diagnostics"
    paused = False
    idx, loaded = 0, -1
    frame = None
    print("Xem trực tiếp: Space tạm dừng/chạy; A/D lùi/tiến 1 frame; Q/ESC thoát.", flush=True)
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1200, 650)
        while 0 <= idx < n:
            if idx != loaded:
                if idx != loaded + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    break
                loaded = idx

            def overlay(kind):
                vis = frame.copy()
                if kind == "raw":
                    for x, y, conf in raw.get(idx, []):
                        cv2.circle(vis, (round(x), round(y)), 8, (0, 255, 0), 2)
                        cv2.putText(vis, f"{conf:.2f}", (round(x)+9, round(y)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
                    label = "Raw YOLO"
                else:
                    p = track.get(idx)
                    if p:
                        color = (0, 255, 0) if p["state"] == "det" else (0, 255, 255)
                        cv2.circle(vis, (round(p["x"]), round(p["y"])), 10, color, 2)
                    label = profile
                cv2.putText(vis, f"{label} | {idx+1}/{n}",
                            (16, 32), cv2.FONT_HERSHEY_SIMPLEX, .75,
                            (255, 255, 255), 2)
                return vis

            vis = cv2.hconcat([overlay("raw"), overlay("tracking")]) if mode == "compare" else overlay(mode)
            cv2.imshow(window, vis)
            key = cv2.waitKey(40 if paused else max(1, round(1000 / fps))) & 0xff
            if key in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
            elif key in (ord("a"), ord("A")):
                paused = True
                idx = max(0, idx-1)
            elif key in (ord("d"), ord("D")):
                paused = True
                idx = min(n-1, idx+1)
            elif not paused:
                idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", help="Source video (optional when using --report)")
    p.add_argument("--report", help="Open an existing diagnostics.json without inference")
    p.add_argument("--view", choices=["raw","tracking","compare"], help="Play overlays directly, without writing video")
    p.add_argument("--profile", default="unfiltered", help="Pipeline profile to display")
    p.add_argument("--save-video", action="store_true", help="Opt in to exporting raw_yolo.mp4 (off by default)")
    p.add_argument("--model",default="models/ball_best.pt")
    p.add_argument("--camera",choices=["auto","side"],default="side")
    p.add_argument("--device")
    p.add_argument("--max-frames",type=int,default=600,help="0 = entire video")
    p.add_argument("--output",default="outputs/ball_diagnostics")
    p.add_argument("--tiles",action="store_true")
    p.add_argument("--compare-filters",action="store_true")
    p.add_argument("--with-pose",action="store_true")
    p.add_argument("--acquire-confirm",type=int,choices=[0,2,3],help="Experimental tracker acquisition confirmation frames")
    p.add_argument("--tracker-min-conf",type=float,help="Experimental candidate confidence floor inside tracker only")
    p.add_argument("--acquire-min-conf",type=float,help="Additional confidence floor when acquiring a new ball track")
    p.add_argument("--max-interp",type=int,help="Maximum missing frames filled by final track interpolation (0 disables it)")
    p.add_argument("--max-missed",type=int,help="Experimental tracker loss timeout in frames")
    p.add_argument("--min-seg-len",type=int,help="Experimental minimum final contiguous track length")
    p.add_argument("--ball-tracking-backend",choices=("legacy","v2"),default="legacy",help="Batch ball tracking/event core")
    p.add_argument("--bounce-v81",action="store_true",help="Experimental batch bounce proposals; all review-only")
    p.add_argument("--near-paint",action="store_true",help="Export experimental near paint geometry; requires --bounce-v81")
    p.add_argument("--contact-proxy",action="store_true",help="Export review-only bounding box bottom estimates; requires --near-paint")
    p.add_argument("--track-backfill",action="store_true",help="Experimental Tracker V5 offline start recovery; requires --bounce-v81")
    p.add_argument("--near-paint-hybrid",action="store_true",help="Try V1, V2, then mixed same-frame stripes; requires --near-paint")
    p.add_argument("--bounce-v82",action="store_true",help="Opt in to gap-supported turns and weak exit deferrals; requires --bounce-v81")
    a=p.parse_args()
    if a.bounce_v82 and not a.report and not a.bounce_v81:
        p.error("--bounce-v82 requires --bounce-v81")
    if a.near_paint_hybrid and not a.report and not a.near_paint:
        p.error("--near-paint-hybrid requires --near-paint")
    if a.track_backfill and not a.report and not a.bounce_v81:
        p.error("--track-backfill requires --bounce-v81")
    if a.contact_proxy and not a.report and not a.near_paint:
        p.error("--contact-proxy requires --near-paint")
    if a.near_paint and not a.report and not a.bounce_v81:
        p.error("--near-paint requires --bounce-v81")
    if a.bounce_v81 and not a.report and not a.with_pose:
        p.error("--bounce-v81 requires --with-pose")
    if a.max_missed is not None and a.max_missed < 0:
        p.error("--max-missed must be nonnegative")
    if a.min_seg_len is not None and a.min_seg_len < 1:
        p.error("--min-seg-len must be positive")
    if a.max_interp is not None and a.max_interp < 0:
        p.error("--max-interp must be nonnegative")
    if a.tracker_min_conf is not None and not 0 <= a.tracker_min_conf <= 1:
        p.error("--tracker-min-conf must be between 0 and 1")
    if a.acquire_min_conf is not None and not 0 <= a.acquire_min_conf <= 1:
        p.error("--acquire-min-conf must be between 0 and 1")
    if a.report:
        if a.save_video:
            p.error("--save-video is only available during a new diagnostic run")
        report=json.loads(Path(a.report).read_text(encoding="utf-8"))
        view_report(report, a.video or report["video"], a.view or "tracking", a.profile)
        return
    if not a.video:
        p.error("--video is required unless --report is supplied")
    cfg=load_config();ac=cfg["analyze"];model=resolve(a.model)
    ac["ball_tracking_backend"]=a.ball_tracking_backend
    if a.acquire_confirm is not None:
        ac["tracker"]["acquire_confirm"]=a.acquire_confirm
    if a.tracker_min_conf is not None:
        ac["tracker"]["min_candidate_conf"]=a.tracker_min_conf
    if a.acquire_min_conf is not None:
        ac["tracker"]["acquire_min_conf"]=a.acquire_min_conf
    if a.max_interp is not None:
        ac["tracker"]["max_interp"]=a.max_interp
    if a.max_missed is not None:
        ac["tracker"]["max_missed"]=a.max_missed
    if a.min_seg_len is not None:
        ac["tracker"]["min_seg_len"]=a.min_seg_len
    if not model.is_file():raise SystemExit(f"Không có weights {model}. Không dùng COCO thay thế.")
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    d=BallDetector(model,ac["ball_imgsz"],ac["ball_conf"],a.device)
    d.configure_ball_search(dict(ac,ball_tiles=a.tiles))
    cap=cv2.VideoCapture(a.video)
    if not cap.isOpened():raise SystemExit("Không mở được video")
    frames=[];start=time.perf_counter();writer=None
    try:
        fps=cap.get(cv2.CAP_PROP_FPS) or 30.
        while not a.max_frames or len(frames)<a.max_frames:
            ok,frame=cap.read()
            if not ok:break
            pts=d.model_candidates(frame);stats=dict(d.last_detection_stats)
            frames.append(dict(frame=len(frames),candidates=[list(map(float,q)) for q in pts],**stats))
            if a.save_video and writer is None:
                h,w=frame.shape[:2];writer=cv2.VideoWriter(str(out/"raw_yolo.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
                if not writer.isOpened():raise IOError("Không tạo được raw_yolo.mp4")
            if writer is not None:
                for x,y,c in pts:
                    cv2.circle(frame,(round(x),round(y)),8,(0,255,0),2)
                    cv2.putText(frame,f"{c:.2f}",(round(x)+9,round(y)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
                writer.write(frame)
    finally:
        cap.release()
        if writer is not None:writer.release()
    if not frames:raise SystemExit("Video không có frame đọc được")
    report=dict(video=a.video,model=str(model),decoded_frames=len(frames),
                full_frames=sum(f["full_candidates"]>0 for f in frames),
                raw_frames=sum(bool(f["candidates"]) for f in frames),
                tile_frames=sum(f["tile_candidates"]>0 for f in frames),
                raw_seconds=round(time.perf_counter()-start,2),per_frame=frames)
    import copy
    profiles={"unfiltered":dict(ball_tiles=a.tiles,ball_background_filter=False,ball_local_recovery=False,ball_side_recovery=False)}
    if a.compare_filters:
        profiles["background_only"]=dict(profiles["unfiltered"],ball_background_filter=True)
        profiles["local_only"]=dict(profiles["unfiltered"],ball_local_recovery=True)
        profiles["side_heuristic_only"]=dict(profiles["unfiltered"],ball_side_recovery=True)
    report["tracker_config"]=dict(ac["tracker"])
    report["pipeline"]={}
    for name,changes in profiles.items():
        run=copy.deepcopy(cfg);run["analyze"].update(changes,write_preview=False,reuse_identical_frames=False,bounce_v81_experimental=a.bounce_v81,near_paint_experimental=a.near_paint,contact_proxy_experimental=a.contact_proxy,track_backfill_experimental=a.track_backfill,near_paint_hybrid_experimental=a.near_paint_hybrid,bounce_v82_experimental=a.bounce_v82)
        r=analyze_camera(a.video,a.camera,run,ball_model=str(model),use_pose=a.with_pose,max_frames=a.max_frames,device=a.device)
        report["pipeline"][name]={"meta":r["meta"],"ball":r["ball"],"events":r["events"]}
        if "track_backfill" in r:
            report["pipeline"][name]["track_backfill"]=r["track_backfill"]
            print("Tracker V5 added:",[p["f"] for p in r["track_backfill"]["added"]],flush=True)
        if "contact_proxy" in r:
            report["pipeline"][name]["contact_proxy"]=r["contact_proxy"]
            print("Contact proxy:",[(x["frame"],x["status"],x["contact_image_xy"]) for x in r["contact_proxy"]["rows"]],flush=True)
        if "near_paint" in r:
            report["pipeline"][name]["near_paint"]=r["near_paint"]
            print("Near paint:",{k:v for k,v in r["meta"]["contact_observations"].items() if k.startswith("near_paint_")},flush=True)
        if "bounce_v81" in r:
            report["pipeline"][name]["bounce_v81"]=r["bounce_v81"]
            version=r["bounce_v81"]["version"]
            print(f"V{version} retained:",[e["frame"] for e in r["bounce_v81"]["retained"]],flush=True)
            print(f"V{version} deferred:",[(e["frame"],e["review_reason"]) for e in r["bounce_v81"]["deferred"]],flush=True)
            if "gap_audit" in r["bounce_v81"]:
                print("V8.2 gap audit:",r["bounce_v81"]["gap_audit"],flush=True)
        print(name,r["meta"]["contact_observations"],flush=True)
    (out/"diagnostics.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    print(f"Raw YOLO candidates in {report['raw_frames']}/{len(frames)} frames (not ground truth); {out}")

    if a.view:
        view_report(report, a.video, a.view, a.profile)

if __name__=="__main__":main()
