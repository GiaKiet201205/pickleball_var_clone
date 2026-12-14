"""Kiểm thử v2 trên quỹ đạo tổng hợp: bóng ném xiên nảy 1 lần, có bóng nằm yên và nhiễu đo."""
import math
import unittest
import copy
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import numpy as np

from pickvar import ball_track_v2 as v2


def synthetic(seed=0, fps=30.0):
    rng = np.random.default_rng(seed)
    dets, truth = {}, {}
    for k in range(60):
        t = k / fps
        # rơi xuống tới k=30 rồi nảy lên (xung lực thẳng đứng), vận tốc ngang không đổi
        y = 300 + 14 * k + 0.5 * k * k * .2 if k <= 30 else 300 + 14 * 30 + 0.1 * 900 - 10 * (k - 30) + 0.1 * (k - 30) ** 2
        x = 200 + 12 * k
        truth[k] = (x, y)
        frame = [(x + rng.normal(0, 1.2), y + rng.normal(0, 1.2), .8)] if rng.random() > .12 else []
        frame.append((1100., 150., .7))                    # bóng nằm yên
        dets[k] = frame
    return dets, truth


class BallTrackV2(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(v2.run_all({}, v2.Config()), ([], [], []))
        self.assertEqual(v2.run_all({0: [], 1: []}, v2.Config()), ([], [], []))

    def test_full_court_polygon_prefers_main_ball_over_confident_neighbor(self):
        dets = {f: [(100. + f * 4, 200., .5), (900. + f * 4, 300., .9)] for f in range(20)}
        polygon = [[0, 0], [500, 0], [500, 600], [0, 600]]
        path, _, _ = v2.run_all(dets, v2.Config(), polygon)
        self.assertTrue(path)
        self.assertTrue(all(p['x'] < 500 for p in path))

    def test_invalid_configuration(self):
        for kwargs in ({"fps": 0}, {"sg_window": 6}, {"min_piece": 2},
                       {"max_piece": 3}, {"link_gap": -1}, {"rel_jump": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                v2.Config(**kwargs)

    def test_long_gap_within_live_track_splits_evidence(self):
        dets = {f: [(100 + 4 * f, 200 + f, .8)] for f in list(range(8)) + list(range(14, 24))}
        path, _, display = v2.run_all(dets, v2.Config())
        self.assertEqual(len({p["seg"] for p in path}), 2)
        self.assertFalse(any(8 <= f < 14 for f, *_ in display))

    def test_display_gap_limit_and_window_are_respected(self):
        path = [dict(f=f, x=float(f), y=float(f % 3), seg=0) for f in range(15)]
        a = v2.smooth_for_display(path, [], v2.Config(sg_window=3))
        b = v2.smooth_for_display(path, [], v2.Config(sg_window=11))
        self.assertGreater(max(abs(x[2] - y[2]) for x, y in zip(a, b)), .1)
        gap = [dict(f=f, x=float(f), y=100., seg=0) for f in [0, 1, 7, 8]]
        self.assertEqual([p[0] for p in v2.smooth_for_display(gap, [], v2.Config(), max_fill=4)], [0, 1, 7, 8])

    def test_display_preserves_vertex_without_changing_evidence(self):
        path = [dict(f=f, x=float(f), y=float(f * f), seg=0) for f in range(12)]
        before = copy.deepcopy(path)
        event = dict(frame_exact=5., image_xy=[5., 90.], seg=0)
        display = v2.smooth_for_display(path, [event], v2.Config())
        self.assertEqual([p for p in display if p[0] == 5.], [(5., 5., 90., "vertex")])
        self.assertEqual(path, before)

    def test_scene_adapter_preserves_clock_and_never_joins_cuts(self):
        dets = {f: [(100. + f * 10, 200., .8)] for f in range(20)}
        spans = [dict(start=0, end=9), dict(start=10, end=19)]
        times = {f: 2. + f / 25. for f in dets}
        path, events, display = v2.run_pipeline(dets, v2.Config(), spans, frame_times=times)
        self.assertEqual(events, [])
        self.assertEqual(len({p["seg"] for p in path}), 2)
        self.assertTrue(all(p["t"] == times[p["f"]] for p in path))
        self.assertTrue(all(p["display_only"] for p in display))
        self.assertEqual(len(display), len({p["f"] for p in display}))

    def test_event_fitting_uses_physical_time_and_publishes_original_frame(self):
        times = np.cumsum([.025, .045] * 30)
        bounce_time = times[30]
        path = []
        for f, t in enumerate(times):
            dt = (t - bounce_time) * 30
            path.append(dict(f=f, t=t, x=500 + 5 * dt,
                y=500 + (12 * dt if dt <= 0 else -10 * dt) + .1 * dt * dt, seg=0))
        events = v2.detect_events(path, v2.Config())
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]["frame_exact"], 30., delta=.2)
        self.assertAlmostEqual(events[0]["t"], bounce_time, delta=.01)

    def test_pipeline_selects_v2_and_still_verifies_ground_evidence(self):
        from pickvar.config import load_config
        from pickvar.pipeline import analyze_camera
        cfg = load_config()
        cfg["analyze"].update(ball_tracking_backend="v2", write_preview=False,
            automatic_near_court=False, side_primary_view_only=False,
            ball_model_roi_recovery=False, ball_local_recovery=False, reuse_identical_frames=False)
        dets, _ = synthetic()
        cap = MagicMock()
        image = np.zeros((1080, 1280, 3), np.uint8)
        cap.read.side_effect = [(True, image)] * 60
        cap.get.side_effect = [f * 1000 / 30 for f in range(60)]
        detector = MagicMock(side_effect=[dets[f] for f in range(60)])
        detector.radius_at.return_value = 3.
        detector.note = "mock detector"
        with ExitStack() as stack:
            stack.enter_context(patch('pickvar.pipeline.video_info', return_value=dict(
                fps=30., width=1280, height=1080, n_frames=60)))
            stack.enter_context(patch('pickvar.pipeline.cv2.VideoCapture', return_value=cap))
            stack.enter_context(patch('pickvar.pipeline.BallDetector', return_value=detector))
            stack.enter_context(patch('pickvar.pipeline.finalize_track', side_effect=AssertionError("legacy path used")))
            stack.enter_context(patch('pickvar.pipeline.compute_events', side_effect=AssertionError("legacy events used")))
            verify = stack.enter_context(patch('pickvar.pipeline.verify_ground_contacts',
                side_effect=lambda video, events, *args: events))
            result = analyze_camera('/tmp/mock_v2.mp4', 'side', cfg, use_pose=False, device='cpu')
        self.assertEqual(result['meta']['ball_tracking_backend'], 'v2')
        self.assertEqual(detector.call_count, 60)
        self.assertTrue(result['ball'])
        self.assertTrue(all(p['display_only'] for p in result['display_ball']))
        self.assertTrue(any(e['type'] == 'bounce' for e in verify.call_args.args[1]))
        self.assertEqual(verify.call_args.args[-1], {})  # discard shadows of live-selected balls

    def test_main_ball_ignores_static_ball(self):
        dets, truth = synthetic()
        cfg = v2.Config(fps=30, width=1280)
        path, events, display = v2.run_all(dets, cfg)
        self.assertTrue(path)
        self.assertTrue(all(math.hypot(p["x"] - 1100, p["y"] - 150) > 50 for p in path))
        self.assertEqual(len(path), len({p["f"] for p in path}))   # mỗi frame tối đa 1 điểm

    def test_bounce_found_near_truth_and_display_has_vertex(self):
        dets, truth = synthetic()
        cfg = v2.Config(fps=30, width=1280)
        path, events, display = v2.run_all(dets, cfg)
        bounces = [e for e in events if e["type"] == "bounce"]
        self.assertEqual(len(bounces), 1, events)
        self.assertLessEqual(abs(bounces[0]["frame_exact"] - 30), 1.5)
        self.assertTrue(any(s == "vertex" for *_, s in display))   # góc nhọn tại điểm nảy được giữ

    def test_no_event_on_smooth_arc(self):
        cfg = v2.Config(fps=30, width=1280)
        dets = {k: [(100 + 15 * k + np.random.default_rng(k).normal(0, 1), 500 - 20 * k + .8 * k * k + np.random.default_rng(k + 99).normal(0, 1), .8)]
                for k in range(40)}
        _, events, _ = v2.run_all(dets, cfg)
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
