"""Score and refine a court against all visible painted lines on this image."""
import cv2
import numpy as np
from scipy.optimize import minimize
from .court import COURT_W, COURT_L, NVZ_Y0, NVZ_Y1

_LINES = [([0, 0], [COURT_W, 0]), ([0, COURT_L], [COURT_W, COURT_L]),
          ([0, 0], [0, COURT_L]), ([COURT_W, 0], [COURT_W, COURT_L]),
          ([0, NVZ_Y0], [COURT_W, NVZ_Y0]), ([0, NVZ_Y1], [COURT_W, NVZ_Y1]),
          ([COURT_W/2, 0], [COURT_W/2, NVZ_Y0]),
          ([COURT_W/2, NVZ_Y1], [COURT_W/2, COURT_L])]
_WORLD = np.float32([[0, COURT_L], [COURT_W, COURT_L], [COURT_W, 0], [0, 0]])
_POINTS = np.float32([np.linspace(a, b, 64) for a, b in _LINES]).reshape(-1, 1, 2)


class CourtPaintScore:
    def __init__(self, frame):
        self.scale = min(1., 800 / frame.shape[1])
        image = cv2.resize(frame, None, fx=self.scale, fy=self.scale) if self.scale < 1 else frame
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
        paint = ((hsv[:, :, 1] < 115) & (hsv[:, :, 2] > 125) & (contrast >= 7)).astype(np.uint8)
        self.distance = cv2.distanceTransform(1 - paint, cv2.DIST_L2, 3)

    def line_support(self, corners):
        c = np.asarray(corners, np.float32) * self.scale
        if c.shape != (4, 2) or not np.isfinite(c).all() or not cv2.isContourConvex(c) or abs(cv2.contourArea(c)) < 500:
            return np.zeros(8, dtype=float)
        matrix = cv2.getPerspectiveTransform(_WORLD, c)
        points = cv2.perspectiveTransform(_POINTS, matrix).reshape(8, 64, 2)
        distance = cv2.remap(self.distance, points[:, :, 0], points[:, :, 1],
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=30)
        return np.exp(-.5 * (np.minimum(distance,30.) / 1.6)**2).mean(axis=1)

    def score(self, corners):
        support = self.line_support(corners)
        # A single neighboring sideline or logo cannot dominate a full court.
        return float(.7 * support.mean() + .3 * np.mean(np.sort(support[:4])[:2]))

    def refine(self, corners):
        original = np.asarray(corners, np.float32)
        before = self.score(original)
        radius = min(20., 14. / self.scale)
        base = original.ravel().astype(float)
        result = minimize(lambda p: -self.score(p.reshape(4, 2)), base,
            method='Powell', bounds=[(v-radius, v+radius) for v in base],
            options=dict(maxiter=8, maxfev=220, xtol=.2, ftol=.001))
        proposed = result.x.reshape(4, 2).astype(np.float32)
        after = self.score(proposed)
        return (proposed, after) if after >= before + .008 else (original.copy(), before)

def verify_locked_court(frame, corners):
    """Fresh local paint evidence at the existing geometry, not a blind hold.

    Sample all eight lines. All outer edges and both kitchen lines must have
    support; reject a displaced or zoomed court and let the full detector run.
    """
    support = CourtPaintScore(frame).line_support(corners)
    return bool(np.min(support[:4]) >= .42 and np.min(support[4:6]) >= .38
                and np.mean(support) >= .57)
