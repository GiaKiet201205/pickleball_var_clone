"""Colab data preparation. Proposals never become training labels until reviewed."""
from pathlib import Path
import base64
import hashlib
import json
import shutil


def validate_labels(text):
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5 or parts[0] != '0':
            raise ValueError('Mỗi nhãn phải có đúng: 0 cx cy w h')
        values = list(map(float, parts[1:]))
        if not all(0 <= x <= 1 for x in values) or min(values[2:]) <= 0:
            raise ValueError('Tọa độ YOLO không hợp lệ')


def video_fingerprint(path):
    """Lightweight source identity: size and first/last MiB, not a full-file hash."""
    path = Path(path)
    digest = hashlib.sha256(str(path.stat().st_size).encode())
    with path.open('rb') as stream:
        digest.update(stream.read(1024 * 1024))
        stream.seek(max(0, path.stat().st_size - 1024 * 1024))
        digest.update(stream.read(1024 * 1024))
    return digest.hexdigest()


def extract_queue(video_dir, image_dir, manifest, per_video=150):
    import cv2
    import numpy as np
    video_dir, image_dir = map(Path, (video_dir, image_dir))
    if per_video < 1:
        raise ValueError('Số ảnh/video phải dương')
    image_dir.mkdir(parents=True, exist_ok=True)
    source_record = image_dir / 'sources.json'
    sources = json.dumps(manifest['videos'], sort_keys=True)
    if source_record.exists() and source_record.read_text() != sources:
        raise ValueError('Video nguồn đã đổi. Dùng thư mục ảnh trích mới để tránh tái sử dụng ảnh cũ.')
    source_record.write_text(sources)
    rows = []
    for video in manifest['videos']:
        path = video_dir / video['name']
        if not path.is_file() or path.stat().st_size != video['bytes']:
            raise ValueError(f'Thiếu hoặc sai video: {path}')
        if video.get('fingerprint') and video_fingerprint(path) != video['fingerprint']:
            raise ValueError(f'Video đã đổi nội dung: {path}')
        cap = cv2.VideoCapture(str(path))
        try:
            fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0 or count < 3:
                raise ValueError(f'Không đọc được video: {path}')
            indices = np.unique(np.linspace(0, count - 1, min(per_video, count), dtype=int))
            for index in indices:
                key = f'{path.stem}_{index:06d}'
                image = image_dir / f'{key}.jpg'
                if not image.exists():
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                    ok, frame = cap.read()
                    if not ok or not cv2.imwrite(str(image), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise ValueError(f'Không trích được {path.name} frame {index}')
                rows.append(dict(id=key, image=str(image), video=path.stem,
                                 group=manifest['new_session'], frame=int(index), time=float(index / fps)))
        finally:
            cap.release()
        print(f'{path.name}: {len(indices)} ảnh, {fps:.3f} FPS')
    return rows


def suggest_labels(rows, weights, proposal_dir, reviewed_dir, device=0):
    from ultralytics import YOLO
    proposal_dir, reviewed_dir = Path(proposal_dir), Path(reviewed_dir)
    proposal_dir.mkdir(parents=True, exist_ok=True)
    model = None
    for i, row in enumerate(rows):
        out = proposal_dir / (row['id'] + '.txt')
        if out.exists() or (reviewed_dir / (row['id'] + '.txt')).exists():
            continue
        if model is None:
            model = YOLO(str(weights))
        result = model.predict(row['image'], imgsz=1536, conf=.05, iou=.5,
                               max_det=50, device=device, verbose=False)[0]
        boxes = result.boxes.xywhn.cpu().numpy()
        text = ''.join('0 ' + ' '.join(f'{min(1., max(0., float(v))):.6f}' for v in box) + '\n' for box in boxes)
        validate_labels(text)
        out.write_text(text)
        if (i + 1) % 25 == 0:
            print(f'Gợi ý {i + 1}/{len(rows)}')


def build_dataset(rows, reviewed_dir, replay, destination, min_per_video=80):
    """All four clips share a group; all belong to train, never validation."""
    reviewed_dir, replay, destination = map(Path, (reviewed_dir, replay, destination))
    if not rows or len({r['group'] for r in rows}) != 1:
        raise ValueError('Hàng đợi cần đúng một nhóm buổi quay mới')
    counts = {r['video']: 0 for r in rows}
    selected = []
    for row in rows:
        label = reviewed_dir / (row['id'] + '.txt')
        if label.is_file():
            validate_labels(label.read_text())
            counts[row['video']] += 1
            selected.append((row, label))
    if any(n < min_per_video for n in counts.values()):
        raise ValueError(f'Chưa đủ nhãn đã duyệt: {counts}. Cần ít nhất {min_per_video} ảnh/video; gợi ý chưa duyệt không được tính.')
    positives = sum(bool(label.read_text().strip()) for _, label in selected)
    if positives < max(20, round(len(selected) * .1)):
        raise ValueError('Quá ít ảnh có nhãn bóng; kiểm tra việc click và lưu nhãn.')
    if not any((replay / 'labels/val').glob('*.txt')):
        raise ValueError('Thiếu validation đã duyệt từ video khác buổi quay')
    # A new directory per preparation avoids reusing labels deleted in a later review.
    signature = hashlib.sha256()
    for row, label in selected:
        signature.update((row['id'] + '\n' + label.read_text()).encode())
    replay_manifest = replay / 'manifest.json'
    signature.update(replay_manifest.read_bytes())
    target = destination / signature.hexdigest()[:16]
    if not target.exists():
        staging = target.with_name(target.name + '.partial')
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(replay, staging)
        for row, label in selected:
            shutil.copy2(row['image'], staging / 'images/train' / (row['id'] + '.jpg'))
            shutil.copy2(label, staging / 'labels/train' / label.name)
        import yaml
        (staging / 'dataset.yaml').write_text(yaml.safe_dump(dict(path=str(target), train='images/train',
                                                                val='images/val', names={0: 'ball'})))
        info = dict(new_session=rows[0]['group'], new_clips_train_only=counts, new_positive=positives,
                    new_negative=len(selected) - positives, replay=json.loads(replay_manifest.read_text()),
                    fingerprint=signature.hexdigest())
        (staging / 'review_manifest.json').write_text(json.dumps(info, indent=2))
        staging.rename(target)
    print((target / 'review_manifest.json').read_text())
    return target / 'dataset.yaml'


def review_ui(rows, proposal_dir, reviewed_dir):
    """Multi-ball click labels in Colab. Saving an empty frame is an explicit negative."""
    import uuid
    from google.colab import output
    from IPython.display import HTML, JSON, display
    proposal_dir, reviewed_dir = Path(proposal_dir), Path(reviewed_dir)
    reviewed_dir.mkdir(parents=True, exist_ok=True)
    prefix = 'ball_review_' + uuid.uuid4().hex

    def get_frame(index):
        index = max(0, min(len(rows) - 1, int(index)))
        row = rows[index]
        label = reviewed_dir / (row['id'] + '.txt')
        text = label.read_text() if label.exists() else (proposal_dir / label.name).read_text()
        boxes = [list(map(float, line.split()[1:])) for line in text.splitlines() if line.strip()]
        return JSON(dict(index=index, id=row['id'], boxes=boxes, reviewed=label.exists(),
                         done=sum((reviewed_dir / (r['id'] + '.txt')).exists() for r in rows), total=len(rows),
                         image='data:image/jpeg;base64,' + base64.b64encode(Path(row['image']).read_bytes()).decode()))

    def save_frame(index, boxes):
        row = rows[int(index)]
        text = ''.join('0 ' + ' '.join(f'{float(v):.6f}' for v in box) + '\n' for box in boxes)
        validate_labels(text)
        label = reviewed_dir / (row['id'] + '.txt')
        temporary = label.with_suffix('.tmp')
        temporary.write_text(text)
        temporary.replace(label)
        return JSON(dict(saved=row['id']))

    output.register_callback(prefix + '.get', get_frame)
    output.register_callback(prefix + '.save', save_frame)
    start = next((i for i, r in enumerate(rows) if not (reviewed_dir / (r['id'] + '.txt')).exists()), 0)
    html = r'''
<div id="__PREFIX__">
<p><b>Duyệt TẤT CẢ bóng nhìn thấy</b>, kể cả bóng nằm yên/sân bên cạnh; tracker sẽ chọn bóng chính.
Click trái: thêm hộp. Click phải: xóa hộp gần nhất. Di chuột: kính lúp 6×. Bóng bị che hoàn toàn: không đoán hộp.</p>
<div><button data-action="prev">← Trước (không lưu)</button>
<button data-action="save">Lưu + tiếp →</button><button data-action="empty">Không thấy bóng: lưu ảnh âm + tiếp</button>
<button data-action="clear">Xóa mọi hộp (chưa lưu)</button>
 Cỡ hộp mới (px): <input type="number" min="4" max="80" value="14" style="width:65px" class="size"></div>
<p class="status"></p><div style="display:flex;gap:8px;align-items:flex-start">
<canvas class="image" style="width:calc(100% - 296px);height:auto;max-width:1440px;cursor:crosshair"></canvas>
<canvas class="zoom" width="288" height="288" style="border:1px solid #888;flex-shrink:0;position:sticky;top:0"></canvas></div>
</div>
<script>
(async()=>{
 const root=document.getElementById('__PREFIX__'),canvas=root.querySelector('.image'),ctx=canvas.getContext('2d'),
 zoom=root.querySelector('.zoom'),zc=zoom.getContext('2d'),status=root.querySelector('.status');
 let item=null,boxes=[],busy=false; const image=new Image();
 const invoke=async(action,args)=>(await google.colab.kernel.invokeFunction('__PREFIX__.'+action,args,{})).data['application/json'];
 function draw(){ctx.drawImage(image,0,0);ctx.lineWidth=2;ctx.strokeStyle='#00ff89';
  boxes.forEach(([x,y,w,h])=>ctx.strokeRect((x-w/2)*canvas.width,(y-h/2)*canvas.height,w*canvas.width,h*canvas.height));}
 async function load(index){item=await invoke('get',[index]);boxes=item.boxes;await new Promise((ok,bad)=>{image.onload=ok;image.onerror=bad;image.src=item.image;});
  canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;draw();
  status.textContent=`${item.index+1}/${item.total} · ${item.id} · Đã duyệt ${item.done}/${item.total} · ${item.reviewed?'Đã lưu':'GỢI Ý CHƯA DUYỆT'}`;}
 function pos(e){const r=canvas.getBoundingClientRect();return [(e.clientX-r.left)/r.width*canvas.width,(e.clientY-r.top)/r.height*canvas.height];}
 canvas.onclick=e=>{if(busy||!item)return;const [x,y]=pos(e),size=Number(root.querySelector('.size').value);
  if(!Number.isFinite(size)||size<4||size>80)return;
  boxes.push([x/canvas.width,y/canvas.height,size/canvas.width,size/canvas.height]);draw();};
 canvas.oncontextmenu=e=>{e.preventDefault();if(busy||!boxes.length)return;const [x,y]=pos(e);
  let best=0;boxes.forEach((b,i)=>{if(Math.hypot(b[0]*canvas.width-x,b[1]*canvas.height-y)<Math.hypot(boxes[best][0]*canvas.width-x,boxes[best][1]*canvas.height-y))best=i;});
  boxes.splice(best,1);draw();};
 canvas.onmousemove=e=>{if(!item)return;const [x,y]=pos(e);zc.imageSmoothingEnabled=false;
  zc.clearRect(0,0,288,288);zc.drawImage(image,x-24,y-24,48,48,0,0,288,288);
  zc.strokeStyle='#ff4040';zc.strokeRect(143,120,1,48);zc.strokeRect(120,143,48,1);};
 root.querySelectorAll('button').forEach(button=>button.onclick=async()=>{
  if(busy||!item)return;busy=true;
  try{const action=button.dataset.action;
   if(action==='clear'){boxes=[];draw();}
   else if(action==='prev')await load(Math.max(0,item.index-1));
   else {await invoke('save',[item.index,action==='empty'?[]:boxes]);await load(Math.min(item.total-1,item.index+1));}
  }catch(error){status.textContent='Lỗi: '+error.message;}finally{busy=false;}
 });
 try{await load(__START__);}catch(error){status.textContent='Lỗi: '+error.message;}
})();
</script>'''
    display(HTML(html.replace('__PREFIX__', prefix).replace('__START__', str(start))))
