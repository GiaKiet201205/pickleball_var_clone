"""Offline quality pass: measured image support, curved fits and contact context."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import html
from pathlib import Path

import cv2

from .ball_refinement import extend_measured_tracks
from .config import load_config, resolve
from .contact_context import detect_contact_people
from .ground_contact import ball_shadow
from .motion_recovery import recover_motion_points
from .video_bounce import collect_contacts, render_video


def enhance_contacts(result, *, device='cpu', motion_cache=None, pose_model=None, progress=None):
    """No event labels enter inference. Preserve every original neural observation."""
    if motion_cache is None:
        points,raw=recover_motion_points(result,progress=progress)
    else:
        raw={int(k):v for k,v in motion_cache.items()}
        points=extend_measured_tracks(result,raw)
    snapshots={int(k):v for k,v in result['court_projections'].items()}
    measured={p['f']:p for p in points};shadows={}
    cap=cv2.VideoCapture(result['video'])
    try:
        if not cap.isOpened():raise ValueError(f"Cannot open video: {result['video']}")
        for f in range(result['frames']):
            ok,image=cap.read()
            if not ok:raise ValueError(f'Cannot decode frame {f}')
            if f in measured:
                p=measured[f];shadows[f]=ball_shadow(image,[p['x'],p['y']])
    finally:cap.release()
    settings=result.get('bounce_settings',{})
    kw=dict(image_width=result['image_size'][0],max_missing=settings.get('max_missing_frames',4),
            leg_points=settings.get('leg_points',4),adaptive_windows=True,curved_fit=True,
            allow_image_support=True,size_aware=True)
    targets=set()
    collect_contacts(points,shadows,snapshots,result['fps'],candidate_frames=targets,**kw)
    cfg=load_config()['analyze']
    pose_model=Path(pose_model) if pose_model else resolve(cfg.get('pose_model','yolo11s-pose.pt'))
    people={}
    if pose_model.is_file():
        if progress is not None:progress(0,len(targets),stage='contact_context')
        people=detect_contact_people(result['video'],targets,pose_model,device=device)
    diagnostics={}
    events=collect_contacts(points,shadows,snapshots,result['fps'],people=people,diagnostics=diagnostics,**kw)
    diagnostics['selected_contacts']=len(events)
    quality=dict(source_points=len(result['ball']),measured_points=len(points),
                 added_image_measurements=sum(p.get('state')=='image_det' for p in points),
                 sources=dict(Counter(p.get('measurement_source','model') for p in points)),
                 contact_context_frames=len(people),context_available=bool(people),
                 scope='Offline candidate estimates; no labels enter inference; not ground-contact certification.')
    enhanced=dict(result,ball=points,contacts=events,court_projections=snapshots,
                  bounce_diagnostics=diagnostics,contact_people=people,quality_pass=quality,
                  bounce_settings=dict(settings,adaptive_windows=True,curved_fit=True,
                                       allow_image_support=True,size_aware=True,quality_mode=True))
    return enhanced,raw


def write_review(result, labels, comparison, output):
    """Export original-frame evidence for all remaining misses/unmatched events."""
    from .bounce_audit import _render_record
    import os
    os.environ.setdefault('MPLCONFIGDIR','/tmp/pickleball_bounce_matplotlib')
    output=Path(output);images=output/'review_images';images.mkdir(exist_ok=True)
    metrics=comparison['updated'];detail=metrics['per_video'][result['video']]
    by_frame={row['frame']:row for row in labels if row['type']=='bounce'}
    records=[]
    for f in detail['missed_frames']:
        row=by_frame[int(f)]
        records.append(dict(frame=int(f),label_xy=[float(row['x']),float(row['y'])] if row['x'] and row['y'] else None,
                            reason='Missed labeled bounce',best_attempt=None))
    for f in detail['false_positive_frames']:
        records.append(dict(frame=round(f),label_xy=None,reason='Unmatched detection: review source and labels',best_attempt=None))
    targets={row['frame']:row for row in records}
    cap=cv2.VideoCapture(result['video'])
    try:
        if not cap.isOpened():raise ValueError('Cannot open review video')
        for f in range(max(targets,default=-1)+1):
            ok,image=cap.read()
            if not ok:raise ValueError(f'Cannot decode review frame {f}')
            if f in targets:
                row=targets[f]
                row['nearby_points']=[p for p in result['ball'] if abs(p['f']-f)<=12]
                _render_record(row,image,images/f'frame_{f}.png')
    finally:cap.release()
    rows=''.join(f'<tr><td>{name}</td><td>{m["tp"]}</td><td>{m["fp"]}</td><td>{m["fn"]}</td>'
                 f'<td>{100*m["precision"]:.2f}%</td><td>{100*m["recall"]:.2f}%</td><td>{100*m["f1"]:.2f}%</td></tr>'
                 for name,m in comparison.items())
    cards=''.join(f'<article><h2>Frame {r["frame"]}: {html.escape(r["reason"])}</h2>'
                  f'<img src="review_images/frame_{r["frame"]}.png" alt="Frame {r["frame"]}"></article>' for r in records)
    page=('<!doctype html><html lang="vi"><meta charset="utf-8"><title>Bounce quality review</title>'
          '<style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:0 16px;color:#172033}'
          'img,video{max-width:100%}td,th{padding:10px;border:1px solid #ccc}table{border-collapse:collapse}'
          'article{padding:16px;border:1px solid #ddd;margin:20px 0}</style><h1>Kết quả nhận diện bounce</h1>'
          '<p>So sánh với nhãn thủ công ±2 frame trên clip phát triển. Chưa phải kiểm chứng độc lập trên sân khác. '
          'Không có nhãn nào tham gia suy luận hoặc được tự sửa để khớp detection.</p>'
          '<p>Vòng xanh: detection YOLO; vòng cam: điểm đo ảnh chuyển động có neo quỹ đạo YOLO. '
          'Dấu đỏ: ứng viên chạm sân, vẫn cần xem lại. Điểm đo ảnh không phải dự đoán vị trí hay detection YOLO.</p>'
          '<p><a href="annotated.mp4">Mở video có đánh dấu</a> · <a href="result.json">Dữ liệu kết quả</a></p>'
          '<table><tr><th>Phiên bản</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th><th>F1</th></tr>'
          +rows+'</table><h2>Các điểm còn cần xem lại</h2><p>Unmatched detection được tính FP theo nhãn hiện có; '
          'ảnh để kiểm tra cả detection lẫn độ đầy đủ của nhãn. Không tự coi ứng viên này là nhãn thật.</p>'+cards+'</html>')
    (output/'index.html').write_text(page,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--motion-cache',help='Reuse image measurements from an earlier pass, not event labels')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--render',action='store_true')
    parser.add_argument('--labels',help='Optional manual labels for scoring AFTER inference')
    args=parser.parse_args()
    cfg=load_config()['analyze']
    import torch
    torch.set_num_threads(max(1,int(cfg.get('cpu_threads',4))))
    cv2.setNumThreads(2)
    original=json.loads(Path(args.result).read_text())
    cache=json.loads(Path(args.motion_cache).read_text()) if args.motion_cache else None
    def progress(frame,total,stage='motion'):
        print(f'{stage}: {frame}/{total}',flush=True)
    result,raw=enhance_contacts(original,device=args.device,motion_cache=cache,progress=progress)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    result['quality_pass']['source_result']=str(args.result)
    (output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    (output/'motion_candidates.json').write_text(json.dumps(raw,allow_nan=False))
    if args.labels:
        from .bounce_evaluation import read_labels,evaluate
        labels=read_labels(args.labels)
        if {r['video'] for r in labels}!={result['video']}:
            raise ValueError('Labels must cover exactly the result video')
        comparison={}
        for name,r in [('baseline',original),('updated',result)]:
            m=evaluate(labels,[dict(video=r['video'],frame=e['frame_exact']) for e in r['contacts']])
            comparison[name]=m
            (output/f'metrics_{name}.json').write_text(json.dumps(m,indent=2,allow_nan=False))
            print(f'{name}: TP={m["tp"]} FP={m["fp"]} FN={m["fn"]} F1={m["f1"]:.3f}',flush=True)
        (output/'comparison.json').write_text(json.dumps(comparison,indent=2))
        if args.render:write_review(result,labels,comparison,output)
    if args.render:render_video(result['video'],output/'annotated.mp4',result)
    print(f'Quality result: {output}/result.json',flush=True)


if __name__=='__main__':main()
