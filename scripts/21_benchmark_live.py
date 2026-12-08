"""Measure ball and person inference throughput."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import json
import time
import cv2
import torch
from pickvar.config import load_config,resolve
from pickvar.detectors import BallDetector,PoseTracker


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--video',required=True);ap.add_argument('--time',type=float,default=30)
    ap.add_argument('--device',default='');ap.add_argument('--repeat',type=int,default=3)
    ap.add_argument('--online',action='store_true',help='Đo đường nhận diện từng khung đang phát')
    ap.add_argument('--output',default='outputs/performance/live_benchmark.json')
    a=ap.parse_args();cfg=load_config()['analyze'];cv2.setNumThreads(2)
    if not torch.cuda.is_available() or a.device=='cpu':torch.set_num_threads(cfg.get('cpu_threads',4))
    cap=cv2.VideoCapture(a.video);fps=cap.get(cv2.CAP_PROP_FPS);cap.set(cv2.CAP_PROP_POS_MSEC,a.time*1000)
    ok,frame=cap.read();cap.release()
    if not ok:raise SystemExit('Không đọc được khung video.')
    device=a.device or None
    side=resolve(cfg.get('side_ball_model','models/ball_side_primary.pt'))
    ball=side if side.is_file() else resolve(cfg['ball_model'])
    report=dict(cuda_available=torch.cuda.is_available(),requested_device=a.device or 'auto',source_fps=fps,modules={})
    constructors={'ball':lambda:BallDetector(ball,cfg['ball_imgsz'],cfg['ball_conf'],device),
                  'person_pose':lambda:PoseTracker(cfg['pose_model'],cfg['pose_imgsz'],cfg['pose_conf'],device,view='side',**cfg['player'])}
    for name,create in constructors.items():
        model=create();predict=model.stream_frame if a.online and name=='person_pose' else model
        predict(frame)  # warm-up is excluded from throughput
        times=[];counts=[]
        for _ in range(max(1,a.repeat)):
            if torch.cuda.is_available() and device!='cpu':torch.cuda.synchronize()
            start=time.perf_counter();observations=predict(frame)
            if torch.cuda.is_available() and device!='cpu':torch.cuda.synchronize()
            times.append(time.perf_counter()-start);counts.append(len(observations))
        report['modules'][name]=dict(seconds=sum(times)/len(times),detections=len(observations),detections_by_repeat=counts,path=getattr(model,'live_person_path',None))
        print(name,report['modules'][name],flush=True)
    m=report['modules'];base=m['ball']['seconds']+m['person_pose']['seconds']/(1 if a.online else cfg['pose_stride'])
    report.update(online=a.online,optimistic_source_fps=1/base,includes_recovery_or_geometry=False,
                  note='Warm single-frame timing, excluding recovery, decoding, geometry and event overhead; not an end-to-end realtime certification.')
    out=resolve(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(f'Ước tính tối đa trước các bước phụ: {1/base:.2f} FPS. Video: {fps:.2f} FPS.\n{out}')


if __name__=='__main__':main()
