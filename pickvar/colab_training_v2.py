"""Targeted, manually-reviewed continuation of the 1588 Colab dataset.

This module is embedded in the v2 notebook so the original ZIP still works.
GPU inference produces *proposals*, never training labels.
"""
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

try:
    from .colab_training import (build_dataset, extract_queue, review_ui,
                                 validate_labels, video_fingerprint)
except ImportError:  # Embedded in Colab (original bundle provides this module).
    from colab_training import (build_dataset, extract_queue, review_ui,
                                validate_labels, video_fingerprint)


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    temp.replace(path)


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_copy(source, destination):
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix(destination.suffix+'.tmp')
    shutil.copy2(source,temporary)
    temporary.replace(destination)


def read_boxes(path):
    text=Path(path).read_text()
    validate_labels(text)
    return [tuple(map(float,line.split()[1:])) for line in text.splitlines() if line.strip()]


def write_boxes(path,boxes):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Discard exact duplicate labels only, never silently merge nearby balls.
    lines=list(dict.fromkeys('0 '+' '.join(f'{float(x):.6f}' for x in b) for b in boxes))
    text='\n'.join(lines)+('\n' if lines else '')
    validate_labels(text)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(text);tmp.replace(path)


def pixel_bounds(shape,roi):
    h,w=shape[:2]
    x1,y1,x2,y2=map(float,roi)
    if not (0<=x1<x2<=1 and 0<=y1<y2<=1):
        raise ValueError('FAR_ROI phải là (x1,y1,x2,y2) chuẩn hóa, trong khoảng 0–1.')
    return max(0,round(x1*w)),max(0,round(y1*h)),min(w,round(x2*w)),min(h,round(y2*h))


def remap_crop_boxes(boxes,bounds,shape):
    h,w=shape[:2]
    a,b,c,d=bounds
    return [(max(0.,min(1.,(a+x*(c-a))/w)),max(0.,min(1.,(b+y*(d-b))/h)),
             (c-a)*bw/w,(d-b)*bh/h,conf) for x,y,bw,bh,conf in boxes]


def merge_proposals(first,second,width,height):
    """Prefer existing manual seed/full-frame proposals; merge duplicate centres.
    
    A proposal is NOT accepted as a label. Merge threshold is smaller
    than a typical tiny ball diameter to avoid merging nearby balls.
    """
    result=list(first)
    for box in second:
        x,y,bw,bh=box[:4]
        if not any(
            math.hypot((x-q[0])*width,(y-q[1])*height)<=max(2.,min(6.,.35*max(bw*width,bh*height,q[2]*width,q[3]*height)))
            for q in result
        ):
            result.append(box)
    return result


def predict_boxes(model,image,imgsz=1280):
    # Tensor outputs are normalized to the provided image/crop, not imgsz.
    r=model.predict(image,imgsz=imgsz,conf=.05,iou=.5,max_det=60,device=0,verbose=False)[0]
    xywh=r.boxes.xywhn.cpu().numpy()
    conf=r.boxes.conf.cpu().numpy()
    out=[]
    for b,c in zip(xywh,conf):
        x,y,bw,bh=np.clip(b,0.,1.)
        if bw>0 and bh>0:out.append((float(x),float(y),float(bw),float(bh),float(c)))
    return out


def motion_hint(previous,current,bounds):
    """Ranking only: compact moving yellow/green pixels in the far search area."""
    if previous is None or previous.shape!=current.shape:return 0.
    a,b,c,d=bounds
    now=current[b:d,a:c]
    old=previous[b:d,a:c]
    if not now.size:return 0.
    hsv=cv2.cvtColor(now,cv2.COLOR_BGR2HSV)
    color=cv2.inRange(hsv,(17,65,110),(92,255,255))
    delta=cv2.absdiff(now,old).max(axis=2)
    mask=((color>0)&(delta>=22)).astype(np.uint8)
    _,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    # A moving player/scene change is not a tiny ball; only a hint for review.
    return float(min(4,sum(2<=int(row[4])<=100 and max(row[2:4])<=18 for row in stats[1:])))


def rank_sample(full,far,shape,roi,poster_y,motion):
    h,w=shape[:2]
    x1,y1,x2,y2=roi
    inv=lambda p:x1<=p[0]<=x2 and y1<=p[1]<=y2
    missing=[p for p in far if not any(math.hypot((p[0]-q[0])*w,(p[1]-q[1])*h)<=max(3.,.4*max(p[2]*w,p[3]*h)) for q in full)]
    far_tiny=[p for p in far+full if inv(p) and max(p[2]*w,p[3]*h)<=18]
    posterior=[p for p in far+full if inv(p) and p[1]<=poster_y]
    far_score=3*len(missing)+1.5*len(far_tiny)+2*motion+sum(p[4]<.25 for p in far)
    poster_score=2*len(posterior)+sum(p[4] for p in posterior)
    # No model proposal does not establish a negative; the manual reviewer does.
    missed_score=2*motion+int(not far and not any(inv(p) for p in full))
    return dict(far_score=float(far_score),poster_score=float(poster_score),missed_score=float(missed_score))


def sample_indices(count,fps,old_indices,scan):
    # Midpoint grid avoids duplicating the original evenly-spaced 150 frames.
    proposed=np.unique(np.floor((np.arange(scan)+.5)*count/scan).astype(int))
    exclusion=max(2,round(fps*.35))
    old=sorted(old_indices)
    from bisect import bisect_left
    result=[]
    for f in proposed:
        i=bisect_left(old,int(f))
        if any(abs(old[j]-f)<exclusion for j in (i-1,i) if 0<=j<len(old)):continue
        if 2<=f<count:result.append(int(f))
    return result


def select_mined(records,limit,min_spacing):
    """Balanced ranking, then coverage; don't select adjacent almost-duplicates."""
    chosen=[]
    def add(r):
        if len(chosen)>=limit:return False
        if any(abs(r['frame']-p['frame'])<min_spacing for p in chosen):return False
        chosen.append(r);return True
    for key,fraction in [('far_score',.50),('poster_score',.20),('missed_score',.15)]:
        quota=round(limit*fraction)
        if quota<=0:continue
        accepted=0
        for r in sorted(records,key=lambda r:(-r[key],r['frame'])):
            if r[key]<=0:break
            if add(r):accepted+=1
            if accepted>=quota:break
    # Add time coverage without silently reusing already selected frames.
    while len(chosen)<limit:
        remaining=[r for r in records if all(abs(r['frame']-p['frame'])>=min_spacing for p in chosen)]
        if not remaining:break
        r=max(remaining,key=lambda r:(min((abs(r['frame']-p['frame']) for p in chosen),default=0),-r['frame']))
        add(r)
    return sorted(chosen,key=lambda r:r['frame'])


def mine_new_frames(video_dir,image_dir,manifest,old_rows,weights,review_root,roi,
                    poster_y=.43,scan_per_video=240,new_per_video=80):
    """Persist mined plans/proposals on Drive; reconstruct local JPEGs on a new runtime."""
    from ultralytics import YOLO
    video_dir,image_dir,review_root=map(Path,(video_dir,image_dir,review_root))
    image_dir.mkdir(parents=True,exist_ok=True)
    proposals=review_root/'proposals'
    proposals.mkdir(parents=True,exist_ok=True)
    opts=dict(version=2,weights_sha256=file_sha256(weights),roi=list(roi),poster_y=poster_y,
              scan_per_video=scan_per_video,new_per_video=new_per_video,
              videos=manifest['videos'],old_ids=[r['id'] for r in old_rows])
    signature=hashlib.sha256(json.dumps(opts,sort_keys=True).encode()).hexdigest()[:16]
    plan_dir=review_root/'mining'/signature
    plan_dir.mkdir(parents=True,exist_ok=True)
    atomic_json(plan_dir/'settings.json',opts)
    model=None;rows=[]
    for video in manifest['videos']:
        path=video_dir/video['name']
        if not path.is_file() or path.stat().st_size!=video['bytes'] or (video.get('fingerprint') and video_fingerprint(path)!=video['fingerprint']):
            raise ValueError(f'Video nguồn đã thay đổi: {path}')
        cache=plan_dir/(path.stem+'.json')
        cap=cv2.VideoCapture(str(path))
        try:
            fps=float(cap.get(cv2.CAP_PROP_FPS));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps<=0 or count<3:raise ValueError(f'Video không đọc được: {path}')
            if cache.exists():
                chosen=json.loads(cache.read_text())
                print(f'{path.stem}: tái sử dụng {len(chosen)} frame đã chọn')
            else:
                if model is None:model=YOLO(str(weights))
                old=[r['frame'] for r in old_rows if r['video']==path.stem]
                records=[];indices=sample_indices(count,fps,old,scan_per_video)
                for j,f in enumerate(indices):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,f-2)
                    ok,previous=cap.read()
                    if not ok or not cap.grab():continue
                    ok,image=cap.read()
                    if not ok:continue
                    h,w=image.shape[:2]
                    bounds=pixel_bounds(image.shape,roi);a,b,c,d=bounds
                    full=predict_boxes(model,image,1280)
                    crop=remap_crop_boxes(predict_boxes(model,image[b:d,a:c],1280),bounds,image.shape)
                    merged=merge_proposals(full,crop,w,h)
                    scores=rank_sample(full,crop,image.shape,roi,poster_y,motion_hint(previous,image,bounds))
                    records.append(dict(frame=f,proposals=[list(p[:4]) for p in merged],**scores))
                    if (j+1)%40==0:print(f'{path.stem}: dò {j+1}/{len(indices)}')
                if not records:raise RuntimeError(f'Không dò được ảnh ở {path.stem}')
                chosen=select_mined(records,new_per_video,max(2,round(fps*.5)))
                if not chosen:raise RuntimeError('Không chọn được frame mới')
                atomic_json(cache,chosen)
                print(f'{path.stem}: đã chọn {len(chosen)} ảnh cần duyệt')
            for r in chosen:
                f=r['frame'];key=f'{path.stem}_{f:06d}';image_path=image_dir/(key+'.jpg')
                if not image_path.exists():
                    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,image=cap.read()
                    if not ok or not cv2.imwrite(str(image_path),image,[cv2.IMWRITE_JPEG_QUALITY,95]):
                        raise ValueError(f'Không trích được {key}')
                proposal=proposals/(key+'.txt')
                if not proposal.exists():write_boxes(proposal,r['proposals'])
                rows.append(dict(id=key,image=str(image_path),video=path.stem,group=manifest['new_session'],
                                 frame=f,time=f/fps,far_score=r['far_score'],poster_score=r['poster_score'],
                                 missed_score=r['missed_score']))
        finally:cap.release()
    return rows,signature


def validation_queue(replay,proposal_dir,reviewed_dir,baseline_weights,prior_weights):
    """Seed from existing manual labels and proposals of both models; keep all val separate."""
    from ultralytics import YOLO
    replay,proposal_dir,reviewed_dir=map(Path,(replay,proposal_dir,reviewed_dir))
    proposal_dir.mkdir(parents=True,exist_ok=True);reviewed_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for image in sorted((replay/'images/val').glob('*.jpg')):
        label=replay/'labels/val'/(image.stem+'.txt')
        if not label.exists():raise ValueError(f'Thiếu nhãn validation: {image.name}')
        rows.append(dict(id=image.stem,image=str(image),video='validation',group='validation'))
    if not rows:raise ValueError('Không có ảnh validation')
    models=None
    for i,row in enumerate(rows):
        out=proposal_dir/(row['id']+'.txt')
        if out.exists() or (reviewed_dir/(row['id']+'.txt')).exists():continue
        if models is None:models=[YOLO(str(p)) for p in (baseline_weights,prior_weights)]
        image=cv2.imread(row['image'])
        if image is None:raise ValueError(row['image'])
        h,w=image.shape[:2]
        boxes=read_boxes(replay/'labels/val'/(row['id']+'.txt'))
        for model in models:boxes=merge_proposals(boxes,predict_boxes(model,image,1536),w,h)
        write_boxes(out,[b[:4] for b in boxes])
        if (i+1)%40==0:print(f'Gợi ý validation: {i+1}/{len(rows)}')
    return rows


def required_review(rows,labels,name):
    missing=[r['id'] for r in rows if not (Path(labels)/(r['id']+'.txt')).is_file()]
    print(f'{name}: đã duyệt {len(rows)-len(missing)}/{len(rows)}')
    if missing:raise RuntimeError(f'Chưa duyệt {len(missing)} ảnh {name}. Quay lại cell giao diện; không train nhãn gợi ý.')
    for r in rows:validate_labels((Path(labels)/(r['id']+'.txt')).read_text())


def corrected_replay(original,dest,validation_rows,validation_labels):
    """Separate copy; never rewrite the bundle's historical validation labels."""
    original,dest,validation_labels=map(Path,(original,dest,validation_labels))
    required_review(validation_rows,validation_labels,'validation')
    corrected=json.loads((original/'manifest.json').read_text())
    by_image={row['image']:row for row in corrected['val']}
    for r in validation_rows:
        entry=by_image[Path(r['image']).name];label=validation_labels/(r['id']+'.txt')
        entry['positive']=bool(label.read_text().strip());entry['label_sha256']=file_sha256(label)
    signature=hashlib.sha256(json.dumps(corrected,sort_keys=True).encode()).hexdigest()[:16]
    output=dest/signature
    if not output.exists():
        partial=output.with_name(output.name+'.partial')
        if partial.exists():shutil.rmtree(partial)
        shutil.copytree(original,partial)
        for r in validation_rows:shutil.copy2(validation_labels/(r['id']+'.txt'),partial/'labels/val'/(r['id']+'.txt'))
        atomic_json(partial/'manifest.json',corrected);partial.rename(output)
    return output


def crop_labels(boxes,bounds,shape):
    """Return remapped *reviewed* labels; skip a crop that cuts through a ball."""
    h,w=shape[:2];a,b,c,d=bounds
    result=[]
    for x,y,bw,bh in boxes:
        left,right=(x-bw/2)*w,(x+bw/2)*w
        top,bottom=(y-bh/2)*h,(y+bh/2)*h
        if right<=a or left>=c or bottom<=b or top>=d:continue
        if left<a or right>c or top<b or bottom>d:return None
        result.append(((x*w-a)/(c-a),(y*h-b)/(d-b),bw*w/(c-a),bh*h/(d-b)))
    return result


def augment_reviewed_crops(rows,label_dir,image_dir,roi,max_positive=60,max_negative=12):
    """Add bounded far-zone crops automatically from fully reviewed full frames."""
    label_dir,image_dir=map(Path,(label_dir,image_dir));image_dir.mkdir(parents=True,exist_ok=True)
    limit=Counter();selected=[]
    salt=hashlib.sha256(json.dumps(list(roi)).encode()).hexdigest()[:8]
    # Prioritize mined images, then original ones; mix across all video clips.
    ordered=sorted(rows,key=lambda r:(-r.get('far_score',0)-.35*r.get('poster_score',0),r['id']))
    for row in ordered:
        if limit[(row['video'],True)]>=max_positive and limit[(row['video'],False)]>=max_negative:continue
        path=label_dir/(row['id']+'.txt')
        if not path.exists():raise ValueError(f'Nhãn chưa duyệt: {path}')
        boxes=read_boxes(path)
        image=cv2.imread(row['image'])
        if image is None:raise ValueError(row['image'])
        bounds=pixel_bounds(image.shape,roi);labels=crop_labels(boxes,bounds,image.shape)
        if labels is None:continue
        k=(row['video'],bool(labels));quota=max_positive if labels else max_negative
        if limit[k]>=quota:continue
        limit[k]+=1
        a,b,c,d=bounds;id_=row['id']+'__far_'+salt
        path=image_dir/(id_+'.jpg')
        if not cv2.imwrite(str(path),image[b:d,a:c],[cv2.IMWRITE_JPEG_QUALITY,95]):raise IOError(path)
        write_boxes(label_dir/(id_+'.txt'),labels)
        selected.append(dict(row,id=id_,image=str(path),derived='far_crop'))
    print('Crop tăng cường theo video:',dict(limit))
    return selected


def resolve_run(out,config,dataset_info):
    """Never overwrite an existing run; distinguish fresh, resumable, completed."""
    out=Path(out);path=out/'training_config.json';status_path=out/'status.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if saved!=config:raise ValueError('Run đã có cấu hình/dataset khác. Giữ nguyên dữ liệu cũ hoặc chọn RUN_NAME mới.')
    elif any((out/n).exists() for n in ('last.pt','best.pt','status.json')):
        raise ValueError('Run có checkpoint nhưng thiếu cấu hình; không ghi đè. Chọn RUN_NAME mới.')
    status=json.loads(status_path.read_text()) if status_path.exists() else {}
    if status.get('completed'):
        if not (out/'best.pt').is_file():raise ValueError('Run hoàn thành nhưng thiếu best.pt')
        return 'completed'
    if (out/'last.pt').is_file():return 'resume'
    if (out/'best.pt').is_file():raise ValueError('Thiếu last.pt của run. Tạo RUN_NAME mới để fine-tune từ best.pt.')
    out.mkdir(parents=True,exist_ok=True)
    atomic_json(path,config);atomic_json(status_path,dict(completed=False))
    atomic_copy(dataset_info,out/'data_manifest.json')
    return 'fresh'


def center_recall(model,rows,labels,imgsz=1536):
    """Greedy one-to-one matches; small means bbox <=12px at width 1280, not a court label."""
    labels=Path(labels);count=Counter()
    for row in rows:
        image=cv2.imread(row['image'])
        if image is None:raise ValueError(row['image'])
        h,w=image.shape[:2];truth=read_boxes(labels/(row['id']+'.txt'))
        predicted=predict_boxes(model,image,imgsz)
        count['labels']+=len(truth);count['candidates']+=len(predicted)
        small={i for i,q in enumerate(truth) if max(q[2]*1280,q[3]*h*1280/w)<=12}
        count['small_labels']+=len(small)
        pairs=[]
        for i,q in enumerate(truth):
            for j,p in enumerate(predicted):
                dist=math.hypot((q[0]-p[0])*1280,(q[1]-p[1])*h*1280/w)
                if dist<=6:pairs.append((dist,i,j))
        used_label=set();used_pred=set()
        for _,i,j in sorted(pairs):
            if i in used_label or j in used_pred:continue
            used_label.add(i);used_pred.add(j)
        count['matched']+=len(used_label);count['small_matched']+=len(used_label&small)
        count['unmatched_candidates']+=len(predicted)-len(used_pred)
    return dict(count,recall=count['matched']/max(1,count['labels']),
                small_recall=count['small_matched']/max(1,count['small_labels']))
