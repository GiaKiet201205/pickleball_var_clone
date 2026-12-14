import unittest
from unittest.mock import patch
import cv2
import numpy as np
from pickvar.camera_background import BackgroundAnchor
from pickvar.court_detection import DetectedCourt
from pickvar.near_court import NearCourtTracker, apply_near_half_calls
from pickvar.primary_view import PrimaryViewGate
from pickvar.config import load_config


class CameraBackgroundTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)
        rng = np.random.default_rng(234)
        gray = cv2.GaussianBlur(rng.integers(0, 256, (480, 800), dtype=np.uint8), (3, 3), 0)
        self.frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.corners = np.float32([[280, 160], [520, 160], [720, 440], [80, 440]])
        cv2.fillConvexPoly(self.frame, self.corners.astype(int), (90, 90, 90))
        self.det = DetectedCourt(self.corners, .9, {}, 4.)

    def test_stationary_background_survives_play_area_occlusion(self):
        anchor = BackgroundAnchor()
        self.assertTrue(anchor.set_reference(self.frame, self.corners))
        occluded = self.frame.copy()
        cv2.rectangle(occluded, (310, 260), (490, 430), (160, 160, 160), -1)
        result = anchor.verify(occluded)
        self.assertTrue(result['verified'], result)
        self.assertFalse(result['moved'])
        np.testing.assert_allclose(result['corners'], self.corners, atol=.5)

    def test_small_motion_moves_court_but_large_pan_is_rejected(self):
        anchor = BackgroundAnchor()
        anchor.set_reference(self.frame, self.corners)
        shifted = cv2.warpAffine(self.frame, np.float32([[1, 0, 4], [0, 1, 2]]), (800, 480))
        result = anchor.verify(shifted)
        self.assertTrue(result['verified'], result)
        self.assertTrue(result['moved'])
        np.testing.assert_allclose(result['corners'], self.corners + [4, 2], atol=1.)
        pan = cv2.warpAffine(self.frame, np.float32([[1, 0, 50], [0, 1, 0]]), (800, 480))
        self.assertFalse(anchor.verify(pan)['verified'])

    def test_repeated_matching_never_accumulates_small_motion(self):
        anchor = BackgroundAnchor()
        anchor.set_reference(self.frame, self.corners)
        shifted = cv2.warpAffine(self.frame, np.float32([[1, 0, 4], [0, 1, 2]]), (800, 480))
        for _ in range(8):
            result = anchor.verify(shifted)
        np.testing.assert_allclose(result['corners'], self.corners + [4, 2], atol=1.)

    def test_blank_background_and_scene_cut_are_not_proof(self):
        anchor = BackgroundAnchor()
        self.assertFalse(anchor.set_reference(np.zeros_like(self.frame), self.corners))
        anchor.set_reference(self.frame, self.corners)
        self.assertFalse(anchor.verify(np.zeros_like(self.frame))['verified'])

    def test_long_hold_requires_fresh_background_evidence_and_cannot_call_lines(self):
        tracker = NearCourtTracker(30, stabilize=True, background_hold=True)
        for f in (0, 15, 30):tracker.update(f, self.frame, detected=self.det)
        with patch.object(tracker, '_anchor_paint_support', return_value=False):
            held = tracker.update(240, self.frame, detected=None)[0]
        self.assertIsNotNone(held)
        self.assertTrue(held['background_verified'])
        self.assertEqual(held['corner_scope'], 'full')
        self.assertTrue(held['geometry_held'])
        self.assertFalse(tracker.status()['ready'])
        event = dict(type='bounce', frame=240, frame_exact=240., image_xy=[400., 350.], ground_contact='confirmed')
        result = apply_near_half_calls([event], {}, {240: held}, 30, load_config(), automatic=True)[0]
        self.assertTrue(result['needs_review'])
        self.assertNotIn('verdict', result)
        self.assertIsNone(tracker.update(255, np.zeros_like(self.frame), detected=None)[0])
        self.assertIsNone(tracker._anchor)

    def test_primary_gate_survives_missing_paint_only_with_background_proof(self):
        gate = PrimaryViewGate(30, background_hold=True)
        with patch('pickvar.primary_view.detect_court_from_lines', return_value=self.det):
            self.assertTrue(gate.update(0, self.frame))
        scene = gate.scene_id
        with patch('pickvar.primary_view.detect_court_from_lines', return_value=None):
            self.assertTrue(gate.update(120, self.frame))
            self.assertEqual(gate.reason, 'background_verified_main_view')
            self.assertEqual(gate.scene_id, scene)
            self.assertFalse(gate.update(128, np.zeros_like(self.frame)))

    def test_positive_lateral_detection_clears_the_reference(self):
        tracker = NearCourtTracker(30, stabilize=True, background_hold=True)
        for f in (0, 15, 30):tracker.update(f, self.frame, detected=self.det)
        lateral = DetectedCourt(self.corners, .9, {'side_on': True}, 4.)
        self.assertIsNone(tracker.update(45, self.frame, detected=lateral)[0])
        self.assertIsNone(tracker.background.descriptors)
        self.assertIsNone(tracker.update(60, self.frame, detected=None)[0])


if __name__ == '__main__':unittest.main()
