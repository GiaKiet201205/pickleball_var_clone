"""CPU-friendly domain adaptation from reviewed boxes; preserve source-video split.

Train on native-resolution crops, retaining hard negative images. Validation
uses a fixed tile grid, independent of label locations. Never use prelabels.
Checkpoints are candidates; this script does not change the configured model.
"""
import argparse
import hashlib
import fnmatch
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import yaml
from pickvar.config import ROOT, load_config
from pickvar.video_io import sanitize


def read_labels(path):
    rows = []
    for line in path.read_text().splitlines():
        values = list(map(float, line.split()))
        if len(values) != 5 or values[0] != 0 or not np.isfinite(values).all():
            raise ValueError(f"Invalid reviewed YOLO label: {path}")
        if any(not 0 <= v <= 1 for v in values[1:]) or min(values[3:]) <= 0:
            raise ValueError(f"Invalid box: {path}")
        rows.append(values)
    return rows


def cropped_labels(rows, width, height, left, top, size):
    result = []
    for _, x, y, w, h in rows:
        x, y, w, h = x * width, y * height, w * width, h * height
        a, b, c, d = x - w / 2 - left, y - h / 2 - top, x + w / 2 - left, y + h / 2 - top
        if c <= 0 or d <= 0 or a >= size or b >= size:
            continue
        # Ignore crops that cut a ball in half; never turn that crop into a
        # false negative during training or evaluation.
        if min(a, b) < 0 or max(c, d) > size:
            return None
        result.append([0., (a + c) / 2 / size, (b + d) / 2 / size, w / size, h / size])
    return result


def prepare(output, seed=20261213, tile=512, val_frames=60, train_sources=(), source_limit=200):
    if output.exists():
        raise ValueError(f"Refuse to overwrite dataset: {output}")
    rng = random.Random(seed)
    labels_dir, frames_dir = ROOT / 'data/labels/side', ROOT / 'data/frames/side'
    broadcast = 'Ben-Johns-vs-Tyson-McGuffin---2021-US-Open-Men-s-Singles-GOLD-Highlights-fJJxoKbU4ic'
    if source_limit < 0:
        raise ValueError('source_limit must be nonnegative; zero means all reviewed images')
    reserved = load_config()['dataset'].get('exclude_from_training', [])
    for source in train_sources:
        if source != sanitize(source) or source == 'validation' or any(fnmatch.fnmatchcase(source, p) for p in reserved):
            raise ValueError(f'Invalid or held-out training source: {source}')
    sources = dict(train={'hard_train': source_limit, 'test': 80, broadcast: 80}, val={'validation': val_frames})
    sources['train'].update({source: source_limit for source in train_sources})
    assert not set(sources['train']) & set(sources['val'])
    manifest = dict(seed=seed, tile=tile, sources=sources, samples={},
        note='Reviewed labels only. Validation video was used in previous model selection; not a new held-out test.')
    available = {source: sorted(labels_dir.glob(source + '_*.txt'))
                 for groups in sources.values() for source in groups}
    missing = [source for source, labels in available.items() if not labels]
    if missing:
        raise ValueError(f'No reviewed labels for: {missing}')
    for part, groups in sources.items():
        for folder in ('images', 'labels'):
            (output / folder / part).mkdir(parents=True)
        details = []
        for source, limit in groups.items():
            labels = available[source]
            if limit and len(labels) > limit:
                labels = [labels[int((i + .5) * len(labels) / limit)] for i in range(limit)]
            for label in labels:
                frame = frames_dir / (label.stem + '.jpg')
                image = cv2.imread(str(frame))
                if image is None:
                    raise ValueError(f"Missing image: {frame}")
                h, w = image.shape[:2]
                size = min(tile, h, w)
                rows = read_labels(label)
                if part == 'val':
                    xs = sorted(set([0, max(0, (w - size) // 2), w - size]))
                    ys = sorted(set([0, h - size]))
                    positions = [(x, y) for y in ys for x in xs]
                elif rows:
                    positions = []
                    for _, x, y, bw, bh in rows:
                        for _ in range(2):
                            left = int(np.clip(x * w - rng.uniform(.25, .75) * size, 0, w - size))
                            top = int(np.clip(y * h - rng.uniform(.25, .75) * size, 0, h - size))
                            positions.append((left, top))
                else:
                    positions = [(rng.randint(0, w - size), rng.randint(0, h - size))]
                for left, top in sorted(set(positions)):
                    boxes = cropped_labels(rows, w, h, left, top, size)
                    if boxes is None:
                        continue
                    name = f'{label.stem}_x{left}_y{top}'
                    destination = output / 'images' / part / (name + '.jpg')
                    if not cv2.imwrite(str(destination), image[top:top + size, left:left + size],
                                       [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise OSError(destination)
                    (output / 'labels' / part / (name + '.txt')).write_text(''.join(
                        ' '.join(f'{v:.7f}' for v in box) + '\n' for box in boxes))
                    details.append(dict(name=name, source=source, original_frame=label.stem,
                        label_sha256=hashlib.sha256(label.read_bytes()).hexdigest(), positive=bool(boxes)))
        manifest['samples'][part] = details
    (output / 'dataset.yaml').write_text(yaml.safe_dump(dict(path=str(output.resolve()),
        train='images/train', val='images/val', names={0: 'ball'})))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print({k: dict(images=len(v), positives=sum(p['positive'] for p in v))
           for k, v in manifest['samples'].items()}, flush=True)
    return output / 'dataset.yaml'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/dataset/ball_indoor_crops')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--imgsz', type=int, default=512)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--freeze', type=int, default=23)
    parser.add_argument('--train-source', action='append', default=[], help='Additional reviewed video stem; never use the held-out session')
    parser.add_argument('--source-limit', type=int, default=200, help='Reviewed images per main/additional source; 0 uses all')
    parser.add_argument('--name', default='ball_indoor_head_v1')
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.imgsz, args.threads) <= 0 or min(args.freeze, args.source_limit) < 0:
        parser.error('epochs/batch/imgsz/threads must be positive; freeze/source-limit must be nonnegative')
    data = args.dataset / 'dataset.yaml'
    if data.exists() and (args.train_source or args.source_limit != 200):
        parser.error('Choose a new --dataset directory when changing training sources or source-limit')
    if not data.exists():
        data = prepare(args.dataset, train_sources=args.train_source, source_limit=args.source_limit)
    if args.prepare_only:
        return
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model = YOLO(str(ROOT / 'models/ball_candidate_v2.pt'))
    # Ultralytics CPU device selection resets the PyTorch thread count.
    model.add_callback('on_train_start', lambda trainer: torch.set_num_threads(args.threads))
    model.add_callback('on_val_start', lambda validator: torch.set_num_threads(args.threads))
    model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=0, freeze=args.freeze, optimizer='AdamW', lr0=.0003,
        lrf=.2, warmup_epochs=.5, cos_lr=True, patience=args.epochs,
        mosaic=0., close_mosaic=0, mixup=0., copy_paste=0., degrees=0.,
        translate=.05, scale=.15, flipud=0., fliplr=.5, hsv_h=.01, hsv_s=.3, hsv_v=.3,
        amp=False, plots=False, cache=False, seed=20261213, deterministic=True,
        project=str(ROOT / 'runs'), name=args.name, exist_ok=False)
    best = Path(model.trainer.best)
    destination = ROOT / 'models/ball_indoor_head_candidate.pt'
    shutil.copy2(best, destination)
    print(f'Candidate only: {destination}. Evaluate before promotion.', flush=True)


if __name__ == '__main__':
    main()
