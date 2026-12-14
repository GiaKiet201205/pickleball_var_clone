"""Generate unreviewed training suggestions from short, bracketed ball gaps."""
import numpy as np


def gap_proposals(ball, events=(), fps=30., max_gap=8, support=3, max_error=3.):
    if fps <= 0 or max_gap < 1 or support < 2 or max_error <= 0:
        raise ValueError('Require positive fps/max_gap/max_error and support >= 2')
    groups = {}
    for p in ball:
        if p.get('state') != 'det' or p.get('display_only') or p.get('conf', 0) < .1:
            continue
        if not np.isfinite([p['x'], p['y'], p.get('t', p['f'] / fps)]).all():
            continue
        groups.setdefault((p.get('scene', 0), p['seg']), {})[p['f']] = p
    event_frames = [e.get('frame_exact', e.get('frame')) for e in events]
    out = []
    for key, values in groups.items():
        points = sorted(values.values(), key=lambda p: p['f'])
        for i in range(support - 1, len(points) - support):
            left, right = points[i], points[i + 1]
            gap = right['f'] - left['f'] - 1
            if not 1 <= gap <= max_gap:
                continue
            context = points[i - support + 1:i + support + 1]
            frames = np.array([p['f'] for p in context], float)
            if any(e is not None and frames[0] - 1 <= e <= frames[-1] + 1 for e in event_frames):
                continue  # Never smooth a known bounce/hit into a flying arc.
            if np.max(np.diff(frames[:support])) > 3 or np.max(np.diff(frames[support:])) > 3:
                continue
            times = np.array([p.get('t', p['f'] / fps) for p in context], float)
            if np.any(np.diff(times) <= 0):
                continue
            clock = (times - times[support - 1]) * fps
            xy = np.array([[p['x'], p['y']] for p in context], float)
            design = np.column_stack([np.ones(len(clock)), clock, clock**2])
            coef = np.linalg.lstsq(design, xy, rcond=None)[0]
            error = float(np.max(np.linalg.norm(design @ coef - xy, axis=1)))
            if error > max_error:
                continue
            # Independent legs must agree through the missing interval. This
            # rejects many unknown direction changes hidden inside the gap.
            a = np.polyfit(clock[:support], xy[:support], min(2, support - 1))
            b = np.polyfit(clock[support:], xy[support:], min(2, support - 1))
            for f in range(left['f'] + 1, right['f']):
                t = float(np.interp(f, frames, times))
                dt = (t - times[support - 1]) * fps
                pos = np.array([1, dt, dt * dt]) @ coef
                disagreement = float(np.linalg.norm(np.polyval(a, dt) - np.polyval(b, dt)))
                if disagreement > max(6., max_error * 3):
                    continue
                out.append(dict(frame=f, x=float(pos[0]), y=float(pos[1]), t=t,
                    fit_error_px=error, leg_disagreement_px=disagreement,
                    context_frames=frames.astype(int).tolist(), scene=key[0], seg=key[1],
                    reviewed=False, kind='gap_prediction'))
    return sorted(out, key=lambda p: (p['fit_error_px'] + p['leg_disagreement_px'] / 3, p['frame']))
