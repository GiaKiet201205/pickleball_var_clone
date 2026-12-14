"""Export gap-frame images and predicted boxes for manual review, never labels."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from pickvar.config import load_config, path_of
from pickvar.gap_mining import gap_proposals
from pickvar.video_io import sanitize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--video', type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/indoor_recovery/gap_queue.json'))
    parser.add_argument('--max-frames', type=int, default=300)
    parser.add_argument('--max-gap', type=int, default=8)
    parser.add_argument('--support', type=int, default=3)
    parser.add_argument('--max-error', type=float, default=3.)
    parser.add_argument('--box-px', type=float, default=16.)
    parser.add_argument('--spacing', type=int, default=2)
    parser.add_argument('--unknown-frames', type=int, default=0,
        help='Also export unlocalized missing-ball frames near observed play; no prelabel or negative label')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refuse to overwrite an existing queue manifest')
    if min(args.max_frames, args.max_gap, args.spacing, args.box_px) <= 0:
        parser.error('Counts, spacing and box size must be positive')
    if args.unknown_frames < 0:parser.error('unknown-frames must be nonnegative')
    result = json.loads(args.result.read_text())
    source = Path(result.get('video') or result['meta']['video'])
    video = args.video or source
    if not video.is_file():
        parser.error(f'Source video is unavailable: {video}')
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    if video.resolve() != source.resolve():
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            parser.error('Override video must match the result source byte-for-byte')
    stem = sanitize(source.stem)
    if stem in ('validation', 'test'):
        parser.error('Use a training source; do not mine the validation clip into training')
    fps = result.get('fps') or result['meta']['fps']
    cfg = load_config()
    frames_dir, pre_dir, labels_dir = (path_of(cfg, k) / 'side' for k in ('frames', 'prelabels', 'labels'))
    for folder in (frames_dir, pre_dir):folder.mkdir(parents=True, exist_ok=True)
    suggestions = gap_proposals(result['ball'], result.get('contacts', result.get('events', [])),
        fps, args.max_gap, args.support, args.max_error)
    selected = {}
    for p in suggestions:
        name = f'{stem}_{p["frame"]:06d}'
        if any((folder / (name + suffix)).exists() for folder, suffix in
               ((frames_dir, '.jpg'), (pre_dir, '.txt'), (labels_dir, '.txt'))):
            continue
        if any(abs(p['frame'] - f) < args.spacing for f in selected):continue
        selected[p['frame']] = p
        if len(selected) >= args.max_frames:break
    if args.unknown_frames:
        import bisect
        measured = sorted(p['f'] for p in result['ball'] if p.get('state') == 'det' and not p.get('display_only'))
        measured_set = set(measured)
        pool = []
        for f in range(measured[0], measured[-1] + 1) if measured else []:
            name = f'{stem}_{f:06d}'
            if f in measured_set or f in selected or any((folder / (name + suffix)).exists()
                    for folder, suffix in ((frames_dir, '.jpg'), (pre_dir, '.txt'), (labels_dir, '.txt'))):continue
            i = bisect.bisect_left(measured, f)
            nearest = min(abs(f - measured[j]) for j in (i - 1, i) if 0 <= j < len(measured))
            if nearest <= max(12, round(fps * .75)):pool.append(f)
        n = min(args.unknown_frames, args.max_frames - len(selected), len(pool))
        for i in range(n):
            f = pool[int((i + .5) * len(pool) / n)]
            selected[f] = dict(frame=f, kind='unlocalized_missing_frame', reviewed=False)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError(f'Cannot open {video}')
    items = []
    try:
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        expected = result.get('frames', result.get('meta', {}).get('n_frames_processed'))
        if expected != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError('Use a full-source result; partial or remapped frame indices are ambiguous')
        f = 0
        while selected and f <= max(selected) and cap.grab():
            if f in selected:
                ok, image = cap.retrieve()
                if not ok:raise OSError(f'Cannot decode {f}')
                p = selected[f]
                localized = p['kind'] == 'gap_prediction'
                if localized and not (0 <= p['x'] < width and 0 <= p['y'] < height):
                    f += 1;continue
                name = f'{stem}_{f:06d}'
                image_path, prelabel = frames_dir / (name + '.jpg'), pre_dir / (name + '.txt')
                if not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(image_path)
                if not localized:
                    items.append(dict(p, image=str(image_path)))
                    f += 1;continue
                bw = min(args.box_px, 2 * p['x'], 2 * (width - p['x']))
                bh = min(args.box_px, 2 * p['y'], 2 * (height - p['y']))
                if min(bw, bh) <= 0:
                    image_path.unlink();f += 1;continue
                prelabel.write_text(f'0 {p["x"] / width:.7f} {p["y"] / height:.7f} {bw / width:.7f} {bh / height:.7f}\n')
                items.append(dict(p, image=str(image_path), prelabel=str(prelabel)))
            f += 1
    finally:cap.release()
    manifest = dict(video=str(video), video_sha256=digest, source_result=str(args.result),
        reviewed=False, note='Predictions only. Inspect every image. No labels or automatic negatives were created.',
        proposed=len(suggestions), exported=len(items), items=items)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2))
    print(f'{len(suggestions)} suggestions; exported {len(items)} unreviewed frames. No labels changed.')
    print(f'.venv/bin/python scripts/03_label_ball.py --queue {args.output}')


if __name__ == '__main__':main()
