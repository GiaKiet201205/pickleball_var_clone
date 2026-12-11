"""Behavioral regressions for bounded adaptive windows and per-label audit."""
import unittest

from pickvar.bounce_audit import STAGES, audit_support
from pickvar.video_bounce import fit_bounce_candidates


def track():
    return [dict(f=f, t=f/60, x=100+4*f,
                 y=100+8*f if f < 3.5 else 128-6*(f-3.5),
                 state='det', seg=1, scene=0) for f in range(8)]


class BounceFitAudit(unittest.TestCase):
    def test_outer_segment_contamination_can_shrink_one_leg(self):
        points = track()
        points[0]['seg'] = 2
        self.assertFalse(fit_bounce_candidates(points, 60, leg_points=4))
        events = fit_bounce_candidates(points, 60, leg_points=4, adaptive_windows=True)
        self.assertTrue(events)
        event = events[0]
        self.assertAlmostEqual(event['frame_exact'], 3.5)
        self.assertEqual(event['window_policy'], 'adaptive')
        self.assertEqual(event['leg_sizes'], [3,4])
        self.assertGreaterEqual(len(event['evidence_frames']), 7)
        self.assertNotIn(0, event['evidence_frames'])
        self.assertEqual(event['parent_rejection'], 'segment_or_scene')

    def test_impulse_cannot_cross_an_actual_segment_boundary(self):
        points = track()
        for p in points[4:]: p['seg'] = 2
        self.assertFalse(fit_bounce_candidates(points, 60, leg_points=4, adaptive_windows=True))
        for p in points[4:]:
            p['seg'] = 1
            p['scene'] = 1
        self.assertFalse(fit_bounce_candidates(points, 60, leg_points=4, adaptive_windows=True))
        for p in points[4:]:
            p['scene'] = 0
            p['geometry_epoch'] = 1
        self.assertFalse(fit_bounce_candidates(points, 60, leg_points=4, adaptive_windows=True))

    def test_predicted_point_cannot_supply_the_seventh_inlier(self):
        points = track()
        points[0]['seg'] = 2
        points[-1]['state'] = 'pred'
        self.assertFalse(fit_bounce_candidates(points, 60, leg_points=4, adaptive_windows=True))

    def test_smooth_arc_and_low_speed_are_not_rescued_by_shorter_windows(self):
        arc = [dict(f=f, t=f/60, x=100+4*f, y=100+8*f-.8*f*f,
                    state='det', seg=1, scene=0) for f in range(12)]
        self.assertFalse(fit_bounce_candidates(arc, 60, leg_points=4, adaptive_windows=True))
        points = track()
        for p in points:
            p['x'] = 100+(p['x']-100)*.02
            p['y'] = 100+(p['y']-100)*.02
        trace = []
        self.assertFalse(fit_bounce_candidates(points, 60, leg_points=4, adaptive_windows=True, trace=trace))
        self.assertTrue(any(t['reason'] == 'low_speed' for t in trace))
        self.assertTrue(all(t['leg_sizes'] in ([3,4],[4,4],[4,3]) for t in trace))

    def test_trace_has_exactly_one_terminal_gate_per_attempt(self):
        points = track()
        points[0]['seg'] = 2
        counts, trace = {}, []
        fit_bounce_candidates(points, 60, leg_points=4, adaptive_windows=True,
                              diagnostics=counts, trace=trace)
        self.assertEqual(counts['windows'], len(trace))
        self.assertEqual(counts['windows'], sum(counts.get(reason, 0) for reason in STAGES))
        self.assertTrue(all('bracket_frames' in t and 'frames' in t for t in trace))

    def test_audit_uses_full_track_trace_and_reports_missing_support(self):
        points = track()
        points[0]['seg'] = 2
        trace = []
        fit_bounce_candidates(points, 60, leg_points=4, trace=trace)
        labels = [dict(video='v',frame=4,type='bounce',x='114',y='128'),
                  dict(video='v',frame=100,type='bounce',x='',y='')]
        empty = dict(per_video={'v':dict(matches=[])})
        updated = dict(per_video={'v':dict(matches=[dict(label_frame=4)])})
        records = audit_support(dict(video='v',fps=60,ball=points), labels, trace, empty, updated)
        self.assertFalse(records[0]['baseline_match'])
        self.assertTrue(records[0]['updated_match'])
        self.assertEqual(records[1]['reason'], 'insufficient_points')
        self.assertEqual(records[0]['attempts'], trace)


if __name__ == '__main__':
    unittest.main()
