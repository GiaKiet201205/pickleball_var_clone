"""Regression tests for bounded frame prefetch; no GPU or video files needed."""
import time

import cv2
import pytest

from pickvar.frame_prefetch import FramePrefetcher


class FakeCapture:
    def __init__(self, count):
        self.count = count
        self.index = 0

    def read(self):
        if self.index >= self.count:
            return False, None
        value = self.index
        self.index += 1
        return True, value

    def get(self, key):
        assert key == cv2.CAP_PROP_POS_MSEC
        return self.index * 40.0


def test_prefetch_keeps_order_and_timestamps():
    prefetch = FramePrefetcher(FakeCapture(30), max_frames=3).start()
    try:
        got = []
        while True:
            ok, frame, timestamp = prefetch.read()
            if not ok:
                break
            got.append((frame, timestamp))
        assert [frame for frame, _ in got] == list(range(30))
        assert [round(t, 3) for _, t in got] == [round((i + 1) * .04, 3) for i in range(30)]
    finally:
        prefetch.close()


def test_close_while_queue_full():
    prefetch = FramePrefetcher(FakeCapture(1000), max_frames=1).start()
    time.sleep(.03)
    prefetch.close()
    assert not prefetch.thread.is_alive()


def test_decoder_exception_propagates():
    class BrokenCapture(FakeCapture):
        def read(self):
            if self.index == 2:
                raise ValueError("bad frame")
            return super().read()

    prefetch = FramePrefetcher(BrokenCapture(10), max_frames=2).start()
    try:
        assert prefetch.read()[0]
        assert prefetch.read()[0]
        with pytest.raises(RuntimeError, match="Frame decoder failed"):
            prefetch.read()
    finally:
        prefetch.close()
