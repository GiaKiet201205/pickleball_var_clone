"""Package reviewed replay data and current ball weights; never train on this PC."""
import argparse
from collections import defaultdict
import fnmatch
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickvar.config import ROOT, load_config, path_of, resolve
from pickvar.video_io import parse_frame_name, video_info
from pickvar.colab_training import validate_labels, video_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--videos', nargs='+', type=Path,
                        default=sorted((ROOT / 'data/videos').glob('train_1588_*.mp4')))
    parser.add_argument('--val-video', default='validation')
    parser.add_argument('--replay', type=int, default=300)
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs/colab_1588/colab_1588_bundle.zip')
    args = parser.parse_args()
    cfg = load_config()
    weights = resolve(cfg['analyze']['ball_model'])
    if not weights.is_file():
        parser.error(f'Thiếu weights: {weights}')
    if len(args.videos) != 4 or not all(p.is_file() for p in args.videos):
        parser.error('Cần đúng bốn video buổi quay 1588')
    if args.replay < 1:
        parser.error('--replay phải dương')
    new_sources = {p.stem for p in args.videos}
    groups = defaultdict(list)
    reserved = cfg['dataset'].get('exclude_from_training', [])
    for label in sorted((path_of(cfg, 'labels') / 'side').glob('*.txt')):
        image = path_of(cfg, 'frames') / 'side' / (label.stem + '.jpg')
        source, _ = parse_frame_name(label.stem)
        if not image.is_file() or source in new_sources or any(fnmatch.fnmatchcase(source, p) for p in reserved):
            continue
        validate_labels(label.read_text())
        groups[source].append((image, label))
    if args.val_video not in groups:
        parser.error(f'Thiếu nhãn/ảnh validation từ video {args.val_video}')
    training = {key: items[:] for key, items in groups.items() if key != args.val_video}
    rng = random.Random(42)
    for items in training.values():
        rng.shuffle(items)
    replay = []
    while training and len(replay) < args.replay:
        for key in sorted(list(training)):
            if len(replay) >= args.replay:
                break
            replay.append((key, *training[key].pop()))
            if not training[key]:
                del training[key]
    if not replay:
        parser.error('Thiếu dữ liệu cũ đã duyệt để replay')
    selected = {'train': replay, 'val': [(args.val_video, *pair) for pair in groups[args.val_video]]}
    for split, items in selected.items():
        if not any(label.read_text().strip() for _, _, label in items):
            parser.error(f'{split} không có nhãn bóng dương tính')
    manifest = dict(new_session='session_1588', new_clips_split='train', val_source=args.val_video,
                    weights=weights.name, weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                    ultralytics_version=version('ultralytics'),
                    videos=[dict(name=p.name, bytes=p.stat().st_size, fingerprint=video_fingerprint(p), **video_info(p)) for p in args.videos],
                    note='All 4 clips are from the same session. New labels need manual review. Validation is existing development data, not a new unseen match.')
    replay_manifest = {split: [dict(source=source, image=image.name, positive=bool(label.read_text().strip()),
                                    image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                                    label_sha256=hashlib.sha256(label.read_bytes()).hexdigest())
                               for source, image, label in items] for split, items in selected.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix('.tmp')
    # JPEG/checkpoint payloads do not need CPU-intensive recompression.
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_STORED) as archive:
        archive.write(weights, 'weights/start.pt')
        archive.write(ROOT / 'pickvar/colab_training.py', 'colab_training.py')
        archive.writestr('manifest.json', json.dumps(manifest, indent=2))
        archive.writestr('replay/manifest.json', json.dumps(replay_manifest, indent=2))
        for split, items in selected.items():
            for source, image, label in items:
                archive.write(image, f'replay/images/{split}/{image.name}')
                archive.write(label, f'replay/labels/{split}/{label.name}')
        archive.writestr('replay/dataset.yaml', 'train: images/train\nval: images/val\nnames:\n  0: ball\n')
    temporary.replace(args.out)
    (args.out.parent / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'Đã tạo {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)')
    print(f'Replay train: {len(replay)}; validation: {len(groups[args.val_video])}; chưa có nhãn mới tự động nào được dùng để train.')
    print('Upload bundle vào MyDrive/pickvar_1588/ và 4 video vào MyDrive/pickvar_1588/videos/.')
    print('Mở notebooks/train_colab.ipynb trên Colab và chọn GPU. Không có training nào chạy trên máy này.')


if __name__ == '__main__':
    main()
