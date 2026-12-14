"""Compare court visibility with identical detections, without ball inference."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from pickvar.court_detection import detect_court_from_lines
from pickvar.near_court import NearCourtTracker
from pickvar.primary_view import PrimaryViewGate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True)
    parser.add_argument('--duration', type=float, default=30.)
    parser.add_argument('--output', type=Path, default=Path('outputs/indoor_recovery/court_hold'))
    parser.add_argument('--blackout', nargs=2, type=float, help='Optional injected paint-detector failure interval; explicitly synthetic')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():raise ValueError(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.
    trackers = {name: NearCourtTracker(fps, stabilize=True, background_hold=enabled)
                for name, enabled in [('baseline', False), ('background', True)]}
    gates = {name: PrimaryViewGate(fps, background_hold=name == 'background') for name in trackers}
    step = gates['baseline'].interval
    for tracker in trackers.values():tracker.interval = step
    args.output.mkdir(parents=True, exist_ok=True)
    rows, snapshots = [], {}
    f = 0
    try:
        while cap.grab():
            if f % step:
                f += 1;continue
            ok, frame = cap.retrieve()
            if not ok:break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.
            if t > args.duration:break
            detected = detect_court_from_lines(frame)
            injected = bool(args.blackout and args.blackout[0] <= t <= args.blackout[1])
            if injected:detected = None
            row = dict(frame=f, t=t, paint_detected=detected is not None, injected_failure=injected)
            for name, tracker in trackers.items():
                gate = gates[name]
                accepted = gate.update(f, frame, detected=detected)
                if gate.changed:tracker.reset_geometry()
                if accepted:
                    projection, _ = tracker.update(f, frame, detected=gate.detected)
                else:
                    tracker.current = None
                    projection = None
                row[name] = dict(visible=projection is not None, accepted=accepted,
                    stability=tracker.stability_state, projection=projection)
            rows.append(row)
            for target in (12.5, 13.8):
                if target not in snapshots or abs(t - target) < abs(snapshots[target][0] - target):
                    snapshots[target] = (t, frame.copy(), row)
            f += 1
    finally:cap.release()
    summary = dict(video=args.video, duration=args.duration, samples=len(rows),
        injected_failure_seconds=args.blackout,
        note='Identical paint detections and source images; court/gate replay only. Visibility is not IN/OUT accuracy.')
    for name in trackers:
        counts = sum(row[name]['visible'] for row in rows)
        middle = [row for row in rows if 11.8 <= row['t'] <= 14.6]
        summary[name] = dict(visible_samples=counts, fraction=counts / max(1, len(rows)),
            gap_window_visible=sum(row[name]['visible'] for row in middle), gap_window_samples=len(middle),
            background_holds=sum(row[name]['projection'] is not None and
                row[name]['projection'].get('background_verified', False) for row in rows))
    matches = [r['background']['projection']['background_motion'] for r in rows
               if r['background']['projection'] and r['background']['projection'].get('background_motion')]
    if matches:
        summary['background_proof'] = dict(verified_hold_samples=len(matches),
            minimum_inliers=min(m['inliers'] for m in matches),
            maximum_displacement_px=max(m['displacement_px'] for m in matches),
            maximum_median_residual_px=max(m['residual_px'] for m in matches))
    (args.output / 'report.json').write_text(json.dumps(summary, indent=2))
    (args.output / 'samples.json').write_text(json.dumps(rows, indent=2))
    for target, (t, image, row) in snapshots.items():
        panels = []
        for name in trackers:
            panel = image.copy()
            projection = row[name]['projection']
            if projection:
                cv2.polylines(panel, [np.rint(projection['corners']).astype(int)], True, (255, 255, 0), 2)
            cv2.putText(panel, f'{name} | {t:.2f}s | {row[name]["stability"]}', (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2)
            panels.append(cv2.resize(panel, (640, 360)))
        cv2.imwrite(str(args.output / f'comparison_{target:.1f}.jpg'), cv2.hconcat(panels))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':main()
