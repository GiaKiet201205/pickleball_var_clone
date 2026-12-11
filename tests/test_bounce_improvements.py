"""Regression checks; synthetic trajectories do not measure real-video accuracy."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pickvar.bounce_evaluation import evaluate, read_labels
from pickvar.video_bounce import GeometryMemory, analyze_video, fit_bounce_candidates, geometry_at


def court(offset=0):
    return dict(corners=(np.float32([[220,80],[580,80],[720,440],[80,440]])+offset).tolist(),
                H=np.eye(3).tolist(), scene=0, view="perspective", rotation=0, coverage="full")


def trajectory(frames, fps=60, width=1280):
    # Same physical trajectory at every resolution/FPS; impact at t=.1s.
    points = []
    for frame in frames:
        t = frame/fps
        y = 100+480*t if t <= .1 else 148-360*(t-.1)
        points.append(dict(f=frame, t=t, x=(100+240*t)*width/1280, y=y*width/1280,
                           seg=1, scene=0, radius_px=3*width/1280, state="det"))
    return points


class BounceImprovements(unittest.TestCase):
    def test_geometry_hold_expiry_jitter_and_jump(self):
        memory = GeometryMemory(60)
        initial = memory.update(court(), 0, 0)
        held = memory.update(None, 30, 0)
        self.assertTrue(held["held"])
        self.assertEqual(held["coverage"], "held")
        jitter = memory.update(court(2), 60, 0)
        np.testing.assert_allclose(np.asarray(jitter["corners"]), np.asarray(initial["corners"])+.4, atol=1e-4)
        rejected = memory.update(court(40), 90, 0)
        self.assertTrue(rejected["held"])
        shifted = memory.update(court(41), 120, 0)
        self.assertEqual(shifted["scene"], 0)
        self.assertEqual(shifted["geometry_epoch"], 1)
        self.assertIsNone(geometry_at({90:rejected,120:shifted}, 100, 60))
        self.assertIsNone(memory.update(None, 241, 0))
        self.assertIsNone(GeometryMemory(60).update(None, 0, 1))

    def test_gap_fit_and_evidence_boundaries(self):
        points = trajectory([2,3,4,8,9,10])
        events = fit_bounce_candidates(points, 60)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]["frame_exact"], 6)
        self.assertEqual(events[0]["missing_frames"], 3)
        self.assertEqual(events[0]["evidence_frames"], [2,3,4,8,9,10])
        self.assertFalse(fit_bounce_candidates(points, 60, max_missing=2))
        points[3]["scene"] = 1
        self.assertFalse(fit_bounce_candidates(points, 60))
        points[3]["scene"] = 0
        points[2]["state"] = "pred"
        self.assertFalse(fit_bounce_candidates(points, 60))

    def test_robust_fit_requires_three_inliers_on_each_leg(self):
        points = trajectory([1,2,3,4,8,9,10,11])
        points[1]["y"] += 30
        events = fit_bounce_candidates(points, 60, leg_points=4)
        event = min(events, key=lambda e: abs(e["frame_exact"]-6))
        self.assertAlmostEqual(event["frame_exact"], 6)
        self.assertIn(2, event["rejected_frames"])
        self.assertNotIn(2, event["evidence_frames"])
        points[2]["y"] -= 30
        self.assertFalse(fit_bounce_candidates(points, 60, leg_points=4))

    def test_resolution_and_fps_invariance(self):
        for fps in (30,60,120):
            impact = .1*fps
            step = max(1, round(fps/60))
            fs = [int(impact+d*step) for d in (-3,-2,-1,1,2,3)]
            for width in (640,1280,1920,3840):
                events = fit_bounce_candidates(trajectory(fs, fps, width), fps, image_width=width)
                self.assertEqual(len(events), 1, (fps,width))
                self.assertAlmostEqual(events[0]["t"], .1)
                self.assertAlmostEqual(events[0]["ball_center_px"][1], 148*width/1280)

    def test_diagnostics_account_for_every_window(self):
        counts = {}
        points = trajectory(range(14))
        points[4]["t"] = float("nan")
        fit_bounce_candidates(points, 60, diagnostics=counts)
        reasons = ("segment_or_scene", "frame_gap", "timestamps_or_span", "nonfinite_coordinates",
                   "low_speed", "overhead_shape", "side_impulse", "intersection_outside_gap",
                   "fit_residual", "fit_support", "smooth_flight", "accepted")
        self.assertEqual(counts["windows"], sum(counts.get(k,0) for k in reasons))
        self.assertGreater(counts["timestamps_or_span"], 0)

    def test_evaluation_duplicate_negative_and_optimal_matching(self):
        labels = [dict(video="a",frame=f,type="bounce") for f in (0,3)]
        labels.append(dict(video="negative",frame="",type="none"))
        predicted = [dict(video="a",frame=f) for f in (2,4,4)]
        predicted.append(dict(video="negative",frame=8))
        report = evaluate(labels, predicted)
        self.assertEqual((report["tp"],report["fp"],report["fn"]), (2,2,0))
        self.assertAlmostEqual(report["f1"], 2/3)
        with self.assertRaises(ValueError):
            evaluate(labels, [dict(video="unreviewed",frame=2)])
        missed = evaluate(labels, [])
        self.assertEqual(missed["fn"], 2)
        self.assertIsNone(missed["mean_absolute_error_frames"])

    def test_csv_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"labels.csv"
            path.write_text("video,frame,type,x,y\na,6,bounce,124,148\nb,,none,,\n")
            self.assertEqual(read_labels(path)[0]["frame"], 6)
            path.write_text("video,frame,type,x,y\na,6,bounce,,\na,6,hit,,\n")
            with self.assertRaises(ValueError):
                read_labels(path)

    def test_analysis_keeps_tracker_and_maps_tile_radii(self):
        from pickvar.detectors import BallDetector
        from pickvar import video_bounce as module
        from pickvar.config import load_config
        import cv2

        # Avoid weights and codecs; exercise the actual measured detector/tile path.
        class Boxes:
            xyxy = [SimpleNamespace(tolist=lambda: [3.,3.,7.,7.])]
            conf = [.2]
        class Model:
            def predict(self, frame, **kwargs):
                return [SimpleNamespace(boxes=[Boxes()])]
        def init(detector, *args, **kwargs):
            detector.model, detector.classes = Model(), None
            detector.half, detector.device = False, "cpu"
            detector.imgsz, detector.conf, detector.note = 1536, .05, "synthetic"
            detector.background, detector._static_regions = None, []
        class Capture:
            index = 0
            cut_frame = None
            def isOpened(self): return True
            def get(self, prop):
                return 60 if prop == cv2.CAP_PROP_FPS else max(0,self.index-1)*1000/60
            def read(self):
                if self.index >= 120: return False, None
                brightness = self.index%2 + (100 if self.cut_frame is not None and self.index >= self.cut_frame else 0)
                image = np.full((32,64,3),brightness,np.uint8)
                self.index += 1
                return True, image
            def release(self): pass
        class Tracker:
            created = 0
            def __init__(self, **kwargs): Tracker.created += 1
            def set_frame_size(self, *args): pass
            def set_court_hint(self, *args): pass
            def update(self, f, points, **kwargs):
                x,y,conf = points[-1]
                return dict(f=f,x=x,y=y,conf=conf,state="det",seg=1)
        cfg = load_config()
        cfg["analyze"]["ball_tiles"] = True
        cfg["analyze"]["video_bounce"]["quality_mode"] = False
        for cut_frame, quality in ((None, False), (60, False), (None, True)):
            cfg["analyze"]["video_bounce"]["quality_mode"] = quality
            Capture.cut_frame = cut_frame
            Tracker.created = 0
            with tempfile.TemporaryDirectory() as output, \
                 patch.object(BallDetector, "__init__", init), \
                 patch.object(module.cv2, "VideoCapture", return_value=Capture()), \
                 patch.object(module, "BallTracker", Tracker), \
                 patch.object(module, "detect_geometry", side_effect=[court(),None,court(2),None,court(1)]), \
                 patch.object(module, "ball_shadow", return_value=None), \
                 patch.object(module, "render_video"), \
                 patch("pickvar.enhance_bounces.enhance_contacts", side_effect=lambda result, **kw: (dict(result, quality_applied=True), {})) as enhance, \
                 patch("pickvar.config.load_config", return_value=cfg):
                result = analyze_video("synthetic.mp4", None, output, allow_generic=True)
                self.assertEqual(enhance.call_count, int(quality))
                self.assertEqual(bool(result.get("quality_applied")), quality)
                self.assertEqual(Tracker.created, 1 if cut_frame is None else 2)
                self.assertEqual({p["scene"] for p in result["ball"]}, {0} if cut_frame is None else {0,1})
                self.assertEqual(len(result["ball"]), 120)
                self.assertTrue(all(p["radius_px"] == 2 for p in result["ball"]))
                self.assertEqual(result["ball"][0]["x"], 31)
                self.assertEqual(result["ball"][0]["y"], 5)
                self.assertEqual(result["court_projections"][30]["coverage"], "held")
                self.assertTrue((Path(output)/"result.json").is_file())
                json.loads((Path(output)/"result.json").read_text())


if __name__ == "__main__":
    unittest.main()
