"""Compare detector centers on reviewed images with identical inference settings.

Main-ball-only annotations penalize other balls as off-target candidates. This
is useful for the app, but is not exhaustive all-ball detector precision.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from pickvar.config import ROOT, load_config
from pickvar.detectors import BallDetector


def score(rows, threshold, tolerance=6.):
    tp = fp = fn = negatives = negative_fp = 0
    errors = []
    for row in rows:
        predicted = np.asarray([p[:2] for p in row['candidates'] if p[2] >= threshold], float).reshape(-1, 2)
        truth = np.asarray(row['truth'], float).reshape(-1, 2)
        radius = tolerance * row['width'] / 1280.
        pairs = []
        if len(predicted) and len(truth):
            distance = np.linalg.norm(truth[:, None, :] - predicted[None, :, :], axis=2)
            penalty = (len(truth) + 1) * (radius + 1)
            cost = np.full((len(truth), len(predicted) + len(truth)), penalty)
            cost[:, :len(predicted)] = np.where(distance <= radius, distance, penalty * 2)
            a, b = linear_sum_assignment(cost)
            pairs = [(i, j) for i, j in zip(a, b) if j < len(predicted) and distance[i, j] <= radius]
            errors.extend(float(distance[i, j]) for i, j in pairs)
        tp += len(pairs);fp += len(predicted) - len(pairs);fn += len(truth) - len(pairs)
        if not len(truth):
            negatives += 1;negative_fp += int(bool(len(predicted)))
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn), reviewed_negative_images=negatives,
        negative_images_with_candidates=negative_fp,
        mean_center_error_px=float(np.mean(errors)) if errors else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', default=['models/ball_candidate_v2.pt'])
    parser.add_argument('--sources', nargs='+', default=['hard_train', 'validation'])
    parser.add_argument('--samples-per-source', type=int, default=48)
    parser.add_argument('--min-negatives', type=int, default=6, help='Supplement the uniform sample with reviewed no-ball images')
    parser.add_argument('--output', type=Path, default=Path('outputs/indoor_recovery/detector_baseline.json'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--stage', choices=['model', 'filtered'], default='model',
                        help='model: model_candidates; filtered: candidates actually returned after static filtering')
    args = parser.parse_args()
    if args.samples_per_source < 1:parser.error('samples-per-source must be positive')
    if args.min_negatives < 0:parser.error('min-negatives must be nonnegative')
    torch.set_num_threads(4);cv2.setNumThreads(2)
    cfg = load_config()['analyze']
    selected = {}
    for source in args.sources:
        files = sorted((ROOT / 'data/labels/side').glob(source + '_*.txt'))
        if not files:raise ValueError(f'No reviewed labels: {source}')
        n = min(len(files), args.samples_per_source)
        selected[source] = [files[int((i + .5) * len(files) / n)] for i in range(n)]
        negatives = [p for p in files if not p.read_text().strip() and p not in selected[source]]
        have = sum(not p.read_text().strip() for p in selected[source])
        add = min(len(negatives), max(0, args.min_negatives - have))
        selected[source].extend(negatives[int((i + .5) * len(negatives) / add)] for i in range(add))
    report = dict(settings=dict(imgsz=cfg['ball_imgsz'], confidence=cfg['ball_conf'], tiles=cfg['ball_tiles'],
        tile_imgsz=cfg['ball_tile_imgsz'], radius_px_at_1280_width=6.),
        note='Uniform deterministic sample of reviewed images. hard_train is training-domain data. '
             'validation is excluded from this fine-tune, but was used for prior model selection. '
             'Labels describe the main ball, not every neighboring-court ball. Not an independent final test.', models={})
    if args.stage == 'filtered':
        report['settings'].update(candidate_stage='post_static_filter',
            still_objects=bool(cfg.get('aicheckvar', {}).get('still_objects', False)))
        report['note'] += (' Filtered stage calls detector(frame), including configured static filtering. '
                           'Sparse chronological labeled images are not a full-video tracker/event benchmark.')
    if args.output.exists():
        previous = json.loads(args.output.read_text())
        if previous['settings'] != report['settings']:
            raise ValueError('Existing report uses different inference settings')
        report = previous
    report['sampling'] = dict(uniform_images_per_source=args.samples_per_source,
                              minimum_reviewed_negative_images=args.min_negatives)
    for model in args.models:
        detector = BallDetector(model, cfg['ball_imgsz'], cfg['ball_conf'], args.device)
        detector.model.add_callback('on_predict_start', lambda predictor: torch.set_num_threads(4))
        detector.configure_ball_search(cfg)
        digest = hashlib.sha256(Path(model).read_bytes()).hexdigest()
        model_report = report['models'].setdefault(str(model), dict(sha256=digest, sources={}))
        if model_report['sha256'] != digest:raise ValueError('Checkpoint changed; use a new report path')
        for source, files in selected.items():
            existing = model_report['sources'].get(source, {})
            rows = existing.get('cases', [])
            wanted = {str(ROOT / 'data/frames/side' / (p.stem + '.jpg')) for p in files}
            if any(p['image'] not in wanted for p in rows):
                raise ValueError('Sample selection changed; use a new report path')
            cached = {row['image']: row for row in rows}
            for index, label in enumerate(files):
                image = ROOT / 'data/frames/side' / (label.stem + '.jpg')
                if str(image) in cached:
                    if cached[str(image)]['label_sha256'] != hashlib.sha256(label.read_bytes()).hexdigest():
                        raise ValueError('Reviewed label changed; use a new report path')
                    continue
                frame = cv2.imread(str(image))
                if frame is None:raise ValueError(image)
                h, w = frame.shape[:2]
                truth = [[float(p[1]) * w, float(p[2]) * h]
                         for line in label.read_text().splitlines() if (p := line.split())]
                candidates = detector(frame) if args.stage == 'filtered' else detector.model_candidates(frame)
                rows.append(dict(image=str(image), width=w, height=h, truth=truth,
                    label_sha256=hashlib.sha256(label.read_bytes()).hexdigest(),
                    detection_stats=detector.last_detection_stats,
                    candidates=[list(map(float, p)) for p in candidates]))
                model_report['sources'][source] = dict(images=len(rows), expected_images=len(files),
                    complete=len(rows)==len(files),
                    metrics={str(t): score(rows, t) for t in (.05, .1, .15, .25)}, cases=rows)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
                if (index + 1) % 12 == 0:print(f'{model} {source}: {index + 1}/{len(files)}', flush=True)
            model_report['sources'][source] = dict(images=len(rows),
                expected_images=len(files), complete=True,
                metrics={str(t): score(rows, t) for t in (.05, .1, .15, .25)}, cases=rows)
        report['models'][str(model)] = model_report
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    for name, model in report['models'].items():
        for source, result in model['sources'].items():
            print(name, source, result['metrics']['0.05'])


if __name__ == '__main__':main()
