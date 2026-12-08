"""Compare raw YOLO evidence with the actual batch tracker on the same video."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,time
import cv2
from pickvar.config import load_config,resolve
from pickvar.detectors import BallDetector
from pickvar.pipeline import analyze_camera


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",required=True)
    p.add_argument("--model",default="models/ball_best.pt")
    p.add_argument("--camera",choices=["auto","side","top"],default="auto")
    p.add_argument("--device")
    p.add_argument("--max-frames",type=int,default=600,help="0 = entire video")
    p.add_argument("--output",default="outputs/ball_diagnostics")
    p.add_argument("--tiles",action="store_true")
    p.add_argument("--compare-filters",action="store_true")
    p.add_argument("--with-pose",action="store_true")
    a=p.parse_args()
    cfg=load_config();ac=cfg["analyze"];model=resolve(a.model)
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
            if writer is None:
                h,w=frame.shape[:2];writer=cv2.VideoWriter(str(out/"raw_yolo.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
                if not writer.isOpened():raise IOError("Không tạo được raw_yolo.mp4")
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
    report["pipeline"]={}
    for name,changes in profiles.items():
        run=copy.deepcopy(cfg);run["analyze"].update(changes,write_preview=False,reuse_identical_frames=False)
        r=analyze_camera(a.video,a.camera,run,ball_model=str(model),use_pose=a.with_pose,max_frames=a.max_frames,device=a.device)
        report["pipeline"][name]={"meta":r["meta"],"ball":r["ball"],"events":r["events"]}
        print(name,r["meta"]["contact_observations"],flush=True)
    (out/"diagnostics.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    print(f"Raw YOLO candidates in {report['raw_frames']}/{len(frames)} frames (not ground truth); {out}")

if __name__=="__main__":main()
