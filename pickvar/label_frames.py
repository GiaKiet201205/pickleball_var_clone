"""Frame-accurate annotation reads and conservative recovery of legacy seek labels."""
from __future__ import annotations

from collections import OrderedDict
import csv
import hashlib
import json
from pathlib import Path

import cv2


class SequentialLabelFrames:
    """Count decoded frames, never trust random seeking on variable-rate videos.

    A bounded cache makes nearby backward navigation fast. Older frames require
    reopening and decoding from the start, trading seek speed for exact indices.
    """

    def __init__(self, video, max_cache_bytes=128*1024*1024):
        self.video = str(video)
        self.cap = cv2.VideoCapture(self.video)
        self.next_frame = 0
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.max_cache_bytes = max_cache_bytes

    def read(self, index):
        if index < 0:
            raise ValueError("Frame must be nonnegative")
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        if index < self.next_frame:
            self.cap.release()
            self.cap = cv2.VideoCapture(self.video)
            self.next_frame = 0
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {self.video}")
        while self.next_frame <= index:
            ok, image = self.cap.read()
            if not ok:
                raise ValueError(f"Cannot read frame {index} (ended at {self.next_frame})")
            frame = self.next_frame
            self.next_frame += 1
            if frame in self.cache:
                self.cache_bytes -= self.cache.pop(frame).nbytes
            self.cache[frame] = image
            self.cache_bytes += image.nbytes
            while self.cache_bytes > self.max_cache_bytes and len(self.cache) > 1:
                _, removed = self.cache.popitem(last=False)
                self.cache_bytes -= removed.nbytes
        return self.cache[index]

    def release(self):
        self.cap.release()


def recover_seek_labels(labels_path, output_path, report_path):
    """Recover old OpenCV-seek labels by exact decoded-image hashes.

    Only unique, byte-identical frame matches are safe to migrate. Ambiguous,
    missing or colliding mappings abort CSV creation. Original labels survive.
    Use only for labels created by the old random-seek annotator, never for
    labels already repaired or produced by SequentialLabelFrames.
    """
    from .bounce_evaluation import FIELDS, read_labels

    output, report_path = Path(output_path), Path(report_path)
    if output.resolve() == Path(labels_path).resolve() or output.resolve() == report_path.resolve():
        raise ValueError("Use separate paths for original labels, recovered labels and report")
    if report_path.resolve() == Path(labels_path).resolve() or output.exists() or report_path.exists():
        raise FileExistsError("Recovery never overwrites labels or existing reports")
    labels = read_labels(labels_path)
    repaired, mappings, problems = [], [], []
    for video in sorted({row["video"] for row in labels}):
        rows = [row for row in labels if row["video"] == video]
        sought = {}
        cap = cv2.VideoCapture(video)
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video}")
            # Reproduce the original tool's ascending frame navigation.
            for row in sorted((r for r in rows if r["type"] != "none"), key=lambda r: r["frame"]):
                cap.set(cv2.CAP_PROP_POS_FRAMES, row["frame"])
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"Cannot reproduce legacy seek at {video}:{row['frame']}")
                sought[row["frame"]] = hashlib.sha256(image.tobytes()).digest()
        finally:
            cap.release()
        targets = {digest: [] for digest in sought.values()}
        cap = cv2.VideoCapture(video)
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot reopen video: {video}")
            index = 0
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                digest = hashlib.sha256(image.tobytes()).digest()
                if digest in targets:
                    targets[digest].append(index)
                index += 1
        finally:
            cap.release()
        used = set()
        for row in rows:
            if row["type"] == "none":
                repaired.append(dict(row))
                continue
            candidates = targets[sought[row["frame"]]]
            mapping = dict(video=video, type=row["type"], original_frame=row["frame"],
                           exact_matching_frames=candidates)
            mappings.append(mapping)
            if len(candidates) != 1 or candidates[0] in used:
                problems.append(mapping)
                continue
            recovered = candidates[0]
            used.add(recovered)
            mapping.update(recovered_frame=recovered, shift_frames=recovered-row["frame"])
            repaired.append(dict(row, frame=recovered))
    report = dict(method="sha256_exact_decoded_image_match", mappings=mappings, problems=problems,
                  original_labels=str(labels_path), recovered_labels=str(output),
                  changed_labels=sum(m.get("shift_frames", 0) != 0 for m in mappings))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    if problems:
        raise ValueError(f"{len(problems)} ambiguous/missing/colliding labels; CSV not written. See {report_path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(sorted(repaired, key=lambda row: (row["video"], -1 if row["type"] == "none" else row["frame"])))
    return report
