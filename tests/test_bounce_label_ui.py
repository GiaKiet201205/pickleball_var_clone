"""Exercise mouse selection and keyboard feedback without a desktop window."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from pickvar.bounce_evaluation import label_video, read_labels


class BounceLabelUI(unittest.TestCase):
    def test_click_redraw_label_and_revisit(self):
        class Capture:
            def isOpened(self): return True
            def set(self, *args): pass
            def read(self): return True, np.zeros((180, 240, 3), np.uint8)
            def get(self, prop): return 10
            def release(self): pass
        callback, displayed = [], []
        keys = iter((None, ord('b'), ord('d'), ord('a'), ord('q')))
        def wait(delay):
            self.assertEqual(delay, 20)
            key = next(keys)
            if key is None:
                callback[0](cv2.EVENT_LBUTTONDOWN, 120, 120, 0, None)
                return -1
            return key
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(cv2, 'VideoCapture', return_value=Capture()), \
             patch.object(cv2, 'namedWindow'), \
             patch.object(cv2, 'setMouseCallback', side_effect=lambda name, fn: callback.append(fn)), \
             patch.object(cv2, 'imshow', side_effect=lambda name, img: displayed.append(img.copy())), \
             patch.object(cv2, 'waitKey', side_effect=wait), \
             patch.object(cv2, 'destroyAllWindows'):
            path = Path(folder)/'labels.csv'
            label_video('clip.mp4', path)
            labels = read_labels(path)
            self.assertEqual(labels[0]['type'], 'bounce')
            self.assertEqual((labels[0]['x'],labels[0]['y']), ('120','120'))
        self.assertEqual(len(displayed), 5)
        np.testing.assert_array_equal(displayed[0][120,120], [0,0,0])
        np.testing.assert_array_equal(displayed[1][120,120], [0,255,255])
        np.testing.assert_array_equal(displayed[2][120,120], [0,255,0])
        np.testing.assert_array_equal(displayed[3][120,120], [0,0,0])
        np.testing.assert_array_equal(displayed[4][120,120], [0,255,0])


if __name__ == '__main__':
    unittest.main()
