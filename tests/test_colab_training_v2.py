import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pickvar.colab_training_v2 import (pixel_bounds, remap_crop_boxes, merge_proposals,
    crop_labels, sample_indices, select_mined, required_review, corrected_replay,
    augment_reviewed_crops, resolve_run, file_sha256, write_boxes, read_boxes)


def test_crop_remap_and_reject_partial():
    shape=(100,200,3);bounds=pixel_bounds(shape,(.25,.2,.75,.8))
    assert bounds==(50,20,150,80)
    assert remap_crop_boxes([(.5,.5,.1,.1,.8)],bounds,shape)==[(.5,.5,.05,.06,.8)]
    assert crop_labels([(.5,.5,.05,.06)],bounds,shape)==[(.5,.5,.1,.1)]
    assert crop_labels([(.10,.1,.03,.03)],bounds,shape)==[]
    assert crop_labels([(.25,.4,.1,.1)],bounds,shape) is None


def test_proposals_preserve_manual_and_distinct_nearby_balls():
    first=[(.5,.5,.008,.008)]
    assert merge_proposals(first,[(.501,.5,.01,.01,.9),(.51,.5,.01,.01,.9)],1280,720)==[first[0],(.51,.5,.01,.01,.9)]


def test_samples_exclude_old_and_balance_mining():
    old=range(0,1000,100)
    frames=sample_indices(1000,60,old,100)
    assert frames and all(min(abs(f-p) for p in old)>=21 for f in frames)
    records=[dict(frame=f,far_score=1 if f%4==0 else 0,poster_score=1 if f%5==0 else 0,
                  missed_score=1 if f%6==0 else 0) for f in range(0,1000,20)]
    selected=select_mined(records,10,30)
    assert len(selected)==10
    assert all(b['frame']-a['frame']>=30 for a,b in zip(selected,selected[1:]))


def test_review_gate_never_accepts_proposals(tmp_path):
    rows=[dict(id='frame1')]
    with pytest.raises(RuntimeError,match='Chưa duyệt'):
        required_review(rows,tmp_path,'mine')
    write_boxes(tmp_path/'frame1.txt',[])
    required_review(rows,tmp_path,'mine')  # an explicit manual negative is valid


def test_correct_validation_copy_preserves_original_and_updates_hash(tmp_path):
    base=tmp_path/'original';images=base/'images/val';labels=base/'labels/val'
    images.mkdir(parents=True);labels.mkdir(parents=True)
    image=images/'val.jpg';cv2.imwrite(str(image),np.zeros((100,200,3),np.uint8))
    label=labels/'val.txt';write_boxes(label,[])
    manifest=dict(train=[],val=[dict(image='val.jpg',positive=False,label_sha256=file_sha256(label))])
    (base/'manifest.json').write_text(json.dumps(manifest))
    reviewed=tmp_path/'reviewed';write_boxes(reviewed/'val.txt',[(.5,.5,.1,.1)])
    copy=corrected_replay(base,tmp_path/'corrected',[dict(id='val',image=str(image))],reviewed)
    assert not label.read_text()
    assert read_boxes(copy/'labels/val/val.txt')==[(.5,.5,.1,.1)]
    updated=json.loads((copy/'manifest.json').read_text())['val'][0]
    assert updated['positive'] and updated['label_sha256']==file_sha256(reviewed/'val.txt')


def test_crops_only_use_reviewed_and_never_modify_full_label(tmp_path):
    rows=[]
    for i,boxes in enumerate([[(.5,.5,.03,.04)],[(.25,.5,.1,.1)],[]]):
        path=tmp_path/f'{i}.jpg';cv2.imwrite(str(path),np.zeros((100,200,3),np.uint8))
        write_boxes(tmp_path/'labels'/f'{i}.txt',boxes)
        rows.append(dict(id=str(i),image=str(path),video='v',group='g',frame=i))
    initial=(tmp_path/'labels/0.txt').read_text()
    crops=augment_reviewed_crops(rows,tmp_path/'labels',tmp_path/'crops',(.25,.25,.75,.75),max_positive=2,max_negative=1)
    assert len(crops)==2 and not any(c['id'].startswith('1__') for c in crops)
    assert (tmp_path/'labels/0.txt').read_text()==initial
    assert all(c['video']=='v' and c['group']=='g' for c in crops)


def test_run_lifecycle_no_overwrite(tmp_path):
    data=tmp_path/'data_manifest.json';data.write_text('{}')
    out=tmp_path/'run'
    config={'dataset_fingerprint':'a','epochs':60}
    assert resolve_run(out,config,data)=='fresh'
    (out/'last.pt').write_bytes(b'checkpoint')
    assert resolve_run(out,config,data)=='resume'
    with pytest.raises(ValueError,match='dataset khác'):
        resolve_run(out,dict(config,dataset_fingerprint='b'),data)
    assert (out/'last.pt').read_bytes()==b'checkpoint'
    (out/'best.pt').write_bytes(b'best')
    (out/'status.json').write_text('{"completed":true}')
    assert resolve_run(out,config,data)=='completed'


def test_notebook_embeds_exact_tested_helper_and_compiles():
    root=Path(__file__).resolve().parents[1]
    nb=json.loads((root/'notebooks/train_colab_v2.ipynb').read_text())
    code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    assert (root/'pickvar/colab_training_v2.py').read_text().strip() in code
    for i,cell in enumerate(code):compile(cell,f'cell-{i}','exec')
    assert all(not c.get('outputs') for c in nb['cells'])


def test_mining_plan_is_reused_without_gpu_after_runtime_reset(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace
    from pickvar.colab_training_v2 import mine_new_frames
    from pickvar.colab_training import video_fingerprint
    videos=tmp_path/'videos';videos.mkdir()
    path=videos/'v.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),30,(160,100))
    assert writer.isOpened()
    for frame in range(120):
        image=np.zeros((100,160,3),np.uint8)
        cv2.circle(image,(30+frame%50,35),2,(0,240,220),-1)
        writer.write(image)
    writer.release()
    weights=tmp_path/'weights.pt';weights.write_bytes(b'fake checkpoint')
    class Tensor:
        def __init__(self,values):self.array=np.asarray(values,dtype=float)
        def cpu(self):return self
        def numpy(self):return self.array
    class Model:
        def __init__(self,*args):pass
        def predict(self,*args,**kwargs):
            return [SimpleNamespace(boxes=SimpleNamespace(xywhn=Tensor([[.5,.5,.03,.03]]),conf=Tensor([.6])))]
    monkeypatch.setitem(sys.modules,'ultralytics',SimpleNamespace(YOLO=Model))
    manifest=dict(new_session='session',videos=[dict(name=path.name,bytes=path.stat().st_size,fingerprint=video_fingerprint(path))])
    old=[dict(id='v_000000',frame=0,video='v')]
    args=(videos,tmp_path/'images',manifest,old,weights,tmp_path/'review',(.1,.1,.9,.8))
    rows,sig=mine_new_frames(*args,scan_per_video=12,new_per_video=4)
    assert len(rows)==4
    for row in rows:
        assert (tmp_path/'review/proposals'/f"{row['id']}.txt").exists()
        Path(row['image']).unlink()
    class Forbidden:
        def __init__(self,*a):raise AssertionError('GPU should not run a second time')
    monkeypatch.setitem(sys.modules,'ultralytics',SimpleNamespace(YOLO=Forbidden))
    restored,sig2=mine_new_frames(*args,scan_per_video=12,new_per_video=4)
    assert sig==sig2 and rows==restored and all(Path(row['image']).exists() for row in restored)
