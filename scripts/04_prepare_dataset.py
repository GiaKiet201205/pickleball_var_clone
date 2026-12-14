"""Build a YOLO dataset with source-video-disjoint train/validation splits."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse, json, random, shutil, fnmatch
from collections import defaultdict
from pickvar.config import load_config,path_of,cams_of
from pickvar.video_io import parse_frame_name


def split_videos(groups,val_ratio=.2,seed=42,val_videos=None):
    names=sorted(groups)
    if len(names)<2:raise ValueError("Cần ít nhất 2 video nguồn khác nhau; không dùng train làm val.")
    if not 0<val_ratio<1:raise ValueError("val-ratio phải nằm giữa 0 và 1")
    if val_videos:
        val=set(val_videos)
        if val-set(names):raise ValueError(f"Video val không tồn tại: {sorted(val-set(names))}; có: {names}")
    else:
        random.Random(seed).shuffle(names)
        val=set(names[:max(1,min(len(names)-1,round(len(names)*val_ratio)))])
    train=set(names)-val
    if not train or not val:raise ValueError("Train và val đều cần ít nhất một video riêng.")
    return {"train":sorted(train),"val":sorted(val)}


def main():
    cfg=load_config();dc=cfg["dataset"]
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cams",nargs="+",choices=["side"],default=["side"])
    ap.add_argument("--name",default="ball_all_video")
    ap.add_argument("--val-ratio",type=float,default=dc["val_ratio"])
    ap.add_argument("--val-video",action="append",help="Tên stem đã sanitize, có thể dùng nhiều lần")
    ap.add_argument("--overwrite",action="store_true")
    a=ap.parse_args()
    if Path(a.name).name!=a.name or a.name in (".","..",""):raise SystemExit("Tên dataset không hợp lệ")
    groups=defaultdict(list)
    reserved=set(dc.get('exclude_from_training',[]))
    for cam in a.cams:
        for lab in sorted((path_of(cfg,"labels")/cam).glob("*.txt")):
            img=path_of(cfg,"frames")/cam/(lab.stem+".jpg")
            if img.is_file():
                stem,_=parse_frame_name(img.stem)
                if any(fnmatch.fnmatchcase(stem, pattern) for pattern in reserved):continue
                groups[stem].append((cam,img,lab))
    try:parts=split_videos(groups,a.val_ratio,dc["seed"],a.val_video)
    except ValueError as exc:raise SystemExit(str(exc))
    for part,names in parts.items():
        positives=sum(bool(lab.read_text().strip()) for name in names for _,_,lab in groups[name])
        if positives==0:raise SystemExit(f"{part} không có nhãn bóng dương tính; chọn lại video.")
    out=path_of(cfg,"datasets")/a.name
    if out.exists():
        if not a.overwrite:raise SystemExit(f"{out} đã tồn tại; dùng tên khác hoặc --overwrite.")
        shutil.rmtree(out)
    manifest={}
    for part,names in parts.items():
        for folder in ("images","labels"):(out/folder/part).mkdir(parents=True,exist_ok=True)
        manifest[part]={}
        for name in names:
            items=groups[name]
            manifest[part][name]={"images":len(items),"positive":sum(bool(lab.read_text().strip()) for _,_,lab in items)}
            for cam,img,lab in items:
                shutil.copy2(img,out/"images"/part/f"{cam}__{img.name}")
                shutil.copy2(lab,out/"labels"/part/f"{cam}__{lab.name}")
        print(f"{part}: {manifest[part]}")
    (out/"dataset.yaml").write_text("train: images/train\nval: images/val\nnames:\n  0: ball\n",encoding="utf-8")
    (out/"split_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    print(f"Dataset: {out}; video train/val không trùng tên nguồn.")
    print("Nếu hai clip cắt từ cùng trận, đặt chúng vào cùng nhóm nguồn trước khi đánh giá.")

if __name__=="__main__":main()
