"""Small appearance prior for weak side-view YOLO proposals."""
import json
from pathlib import Path
import cv2
import numpy as np


def features(frame, x, y):
    # Fixed relative scales avoid dependence on noisy tiny bounding boxes.
    result = []
    for size in (12, 28, 56):
        n = max(8, round(size * frame.shape[1] / 1280))
        patch = cv2.getRectSubPix(frame, (n, n), (float(x), float(y)))
        grid = cv2.resize(patch, (6, 6), interpolation=cv2.INTER_AREA).astype(float)
        result.extend(((grid - grid.mean(axis=(0, 1))) / 64).ravel())
    return np.array(result)


def load_prior():
    weights = np.array(json.loads(Path(__file__).with_name('ball_patch.json').read_text()))
    return lambda frame, x, y: float(features(frame, x, y) @ weights[:-1] + weights[-1])
