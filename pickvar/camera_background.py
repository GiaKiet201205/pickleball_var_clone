"""Verify camera continuity against a fixed background, excluding court play.

The reference never advances during a hold, so incremental drift cannot turn
into an unlimited camera pan. A successful match is geometry evidence only.
"""
import cv2
import numpy as np


class BackgroundAnchor:
    def __init__(self, max_width=960):
        self.max_width = max_width
        self.orb = cv2.ORB_create(nfeatures=2400, fastThreshold=12)
        self.reset()

    def reset(self):
        self.points = self.descriptors = self.corners = self.shape = self.mask = None
        self.last_result = None

    def _image(self, frame):
        scale = min(1., self.max_width / frame.shape[1])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return gray, scale

    def set_reference(self, frame, corners):
        self.reset()
        corners = np.asarray(corners, np.float32)
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            return False
        gray, scale = self._image(frame)
        mask = np.full_like(gray, 255)
        # Keep walls, roof, fences and the area around the court. Exclude a
        # margin around players chasing balls beside the painted sidelines.
        cv2.fillConvexPoly(mask, np.rint(corners * scale).astype(np.int32), 0)
        mask = cv2.erode(mask, np.ones((25, 25), np.uint8))
        mask[:8] = mask[-8:] = 0
        mask[:, :8] = mask[:, -8:] = 0
        keypoints, descriptors = self.orb.detectAndCompute(gray, mask)
        if descriptors is None or len(keypoints) < 60:
            return False
        self.points = np.float32([k.pt for k in keypoints])
        self.descriptors, self.mask = descriptors, mask
        self.corners, self.shape = corners.copy(), frame.shape[:2]
        return True

    def verify(self, frame):
        def fail(reason):
            self.last_result = dict(verified=False, reason=reason)
            return self.last_result

        if self.descriptors is None or frame.shape[:2] != self.shape:
            return fail('no_reference')
        gray, scale = self._image(frame)
        keys, descriptors = self.orb.detectAndCompute(gray, self.mask)
        if descriptors is None or len(keys) < 60:
            return fail('insufficient_features')
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(self.descriptors, descriptors, k=2)
        matches = [a for pair in pairs if len(pair) == 2 for a, b in [pair] if a.distance < .72 * b.distance]
        # Every destination feature may support at most one match.
        unique = {}
        for m in sorted(matches, key=lambda m: m.distance):
            unique.setdefault(m.trainIdx, m)
        matches = list(unique.values())
        if len(matches) < 60:
            return fail('insufficient_matches')
        src = np.float32([self.points[m.queryIdx] for m in matches])
        dst = np.float32([keys[m.trainIdx].pt for m in matches])
        transform, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
            ransacReprojThreshold=1.5 * scale, maxIters=2000, confidence=.995)
        if transform is None or inliers is None:
            return fail('inconsistent_background')
        keep = inliers.ravel().astype(bool)
        if keep.sum() < 50 or keep.mean() < .65:
            return fail('inconsistent_background')
        residual = np.linalg.norm(src @ transform[:, :2].T + transform[:, 2] - dst, axis=1)
        if np.median(residual[keep]) / scale > 1.:
            return fail('high_reprojection_error')
        h, w = gray.shape
        cells = set((min(3, int(x * 4 / w)), min(2, int(y * 3 / h))) for x, y in src[keep])
        spread = np.ptp(src[keep], axis=0) / [w, h]
        if len(cells) < 4 or min(spread) < .25:
            return fail('local_matches_only')
        matrix = transform.copy()
        matrix[:, 2] /= scale
        zoom = float(np.hypot(matrix[0, 0], matrix[1, 0]))
        angle = float(abs(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))))
        warped = self.corners @ matrix[:, :2].T + matrix[:, 2]
        displacement = float(np.linalg.norm(warped - self.corners, axis=1).max())
        # Only small similarity motion is supported; larger changes require
        # fresh paint detections, including changes with many valid matches.
        if not .98 <= zoom <= 1.02 or angle > 1.5 or displacement > .025 * np.hypot(*self.shape):
            return fail('camera_moved_too_far')
        if not cv2.isContourConvex(warped.astype(np.float32)):
            return fail('invalid_geometry')
        self.last_result = dict(verified=True, reason='background_match',
            inliers=int(keep.sum()), inlier_fraction=float(keep.mean()),
            residual_px=float(np.median(residual[keep]) / scale),
            displacement_px=displacement, moved=displacement > 1.5,
            corners=warped.astype(np.float32).tolist())
        return self.last_result
