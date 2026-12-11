"""Frame index regressions for decoders whose random seeking is inaccurate."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pickvar.label_frames import SequentialLabelFrames, recover_seek_labels
from pickvar.bounce_evaluation import read_labels


class SeekCapture:
    def __init__(self, video):
        self.index = 0
    def isOpened(self): return True
    def set(self, prop, index):
        # Legacy seeking silently returns one earlier frame.
        self.index = max(0, index-1)
    def read(self):
        if self.index >= 8:
            return False, None
        image = np.full((4,4,3), self.index, np.uint8)
        self.index += 1
        return True, image
    def release(self): pass


class LabelFrames(unittest.TestCase):
    def test_navigation_is_sequential_even_after_eviction(self):
        with patch('pickvar.label_frames.cv2.VideoCapture', side_effect=SeekCapture):
            reader = SequentialLabelFrames('vfr.mp4', max_cache_bytes=96)
            for index in (0,4,3,0,2,7,1):
                self.assertEqual(int(reader.read(index)[0,0,0]), index)
                self.assertLessEqual(reader.cache_bytes, 96)
            reader.release()

    def test_recovery_retains_original_and_requires_exact_unique_match(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch('pickvar.label_frames.cv2.VideoCapture', side_effect=SeekCapture):
            root = Path(folder)
            source = root/'labels.csv'
            original = 'video,frame,type,x,y\nvfr.mp4,4,bounce,2,3\nvfr.mp4,7,hit,1,2\n'
            source.write_text(original)
            output, report = root/'recovered.csv', root/'report.json'
            recovery = recover_seek_labels(source, output, report)
            self.assertEqual(source.read_text(), original)
            self.assertEqual([r['frame'] for r in read_labels(output)], [3,6])
            self.assertEqual(recovery['changed_labels'], 2)
            self.assertFalse(json.loads(report.read_text())['problems'])
            with self.assertRaises(FileExistsError):
                recover_seek_labels(source, output, report)

    def test_duplicate_images_are_reported_without_creating_csv(self):
        class DuplicateCapture(SeekCapture):
            def read(self):
                ok, image = super().read()
                if ok: image.fill(1)
                return ok, image
        with tempfile.TemporaryDirectory() as folder, \
             patch('pickvar.label_frames.cv2.VideoCapture', side_effect=DuplicateCapture):
            root = Path(folder)
            source = root/'labels.csv'
            source.write_text('video,frame,type,x,y\nvfr.mp4,4,bounce,2,3\n')
            with self.assertRaises(ValueError):
                recover_seek_labels(source, root/'recovered.csv', root/'report.json')
            self.assertFalse((root/'recovered.csv').exists())
            self.assertEqual(len(json.loads((root/'report.json').read_text())['problems']), 1)


if __name__ == '__main__':
    unittest.main()
