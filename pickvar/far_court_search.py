"""Original-pixel search windows for a baseline camera's distant court.

A court crop is a search hint, never a filter: global candidates outside it
(including OUT balls and high lobs) are still usable.
"""
import numpy as np


def far_court_roi(shape, corners):
    if corners is None:
        return None
    p = np.asarray(corners, dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        return None
    h, w = shape[:2]
    ordered = p[np.argsort(p[:, 1])]
    far = ordered[:2][np.argsort(ordered[:2, 0])]
    near = ordered[2:][np.argsort(ordered[2:, 0])]
    fw = far[1, 0] - far[0, 0]
    nw = near[1, 0] - near[0, 0]
    depth = near[:, 1].mean() - far[:, 1].mean()
    # Reject overhead/rotated and degenerate geometry. Pixel interpolation
    # covers the net even under strong baseline perspective.
    if fw < max(12., .015*w) or nw < 1.15*fw or depth < .04*h:
        return None
    edge = far + .40*(near-far)
    extent = np.vstack((far, edge))
    padx = max(.22*fw, .09*nw, 12.)
    lo = np.floor(extent.min(axis=0)-[padx, max(.65*fw, .18*depth)])
    hi = np.ceil(extent.max(axis=0)+[padx, .08*depth])
    x1, y1 = np.maximum([0, 0], lo).astype(int)
    x2, y2 = np.minimum([w, h], hi).astype(int)
    if x2-x1 < 24 or y2-y1 < 24 or (x2-x1)*(y2-y1) > .8*w*h:
        return None
    return int(x1), int(y1), int(x2), int(y2)


def in_far_roi(point, roi):
    return bool(roi is not None and point is not None and
                roi[0] <= point[0] <= roi[2] and roi[1] <= point[1] <= roi[3])
