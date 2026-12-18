"""Bounded, lossless frame prefetch for sequential OpenCV video reads.

The decoder thread exclusively owns VideoCapture.read/get.  The consumer
receives frames and their source timestamps in order.  Closing while the
queue is full never blocks indefinitely.
"""
from __future__ import annotations

import queue
import threading
import time

import cv2


class FramePrefetcher:
    def __init__(self, capture, max_frames=12):
        self.capture = capture
        self.queue = queue.Queue(maxsize=max(1, int(max_frames)))
        self.stop = threading.Event()
        self.done = threading.Event()
        self.error = None
        self.decode_seconds = 0.0
        self.frames_decoded = 0
        self.thread = threading.Thread(target=self._decode, name="pickleball-frame-decode", daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _decode(self):
        try:
            while not self.stop.is_set():
                tick = time.perf_counter()
                ok, frame = self.capture.read()
                self.decode_seconds += time.perf_counter() - tick
                if not ok:
                    break
                source_time = float(self.capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
                self.frames_decoded += 1
                while not self.stop.is_set():
                    try:
                        self.queue.put((frame, source_time), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self.error = exc
        finally:
            self.done.set()

    def read(self, check=None):
        """Return (ok, frame, timestamp). Propagate decoder failures."""
        while True:
            if check is not None:
                check()
            try:
                frame, source_time = self.queue.get(timeout=0.1)
                return True, frame, source_time
            except queue.Empty:
                if self.done.is_set():
                    if self.error is not None:
                        raise RuntimeError("Frame decoder failed") from self.error
                    return False, None, 0.0

    def close(self):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join()
