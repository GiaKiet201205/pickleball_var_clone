"""Offline video-only court and bounce review. No line adjudication."""
from __future__ import annotations

import argparse
import bisect
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .court import COURT_W, COURT_L, CourtHomography, court_segments
from .court_detection import detect_court_from_lines, detect_top_court
from .ground_contact import ball_shadow, shadow_contact_evidence
from .tracker import BallTracker
from .detectors import BallDetector

WORLD = np.float32([[0, COURT_L], [COURT_W, COURT_L], [COURT_W, 0], [0, 0]])


def _paint_support(frame, h):
    """Sample each painted line; do not count the net as floor paint."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 120), (179, 125, 255))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kernel = max(9, 2 * round(min(frame.shape[:2]) / 100) + 1)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((kernel, kernel), np.uint8))
    mask[contrast < 9] = 0
    radius = max(2, round(max(frame.shape[:2]) / 350))
    mask = cv2.dilate(mask, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    height, width = mask.shape
    supports = {}
    for i, (a, b) in enumerate(court_segments()):
        if i == 4:
            continue
        pts = h.court_to_image(np.linspace(a, b, 120))
        valid = (np.isfinite(pts).all(axis=1) & (pts[:, 0] >= 0) &
                 (pts[:, 0] < width - 1) & (pts[:, 1] >= 0) & (pts[:, 1] < height - 1))
        if valid.mean() < .35:
            supports[i] = None
            continue
        p = np.rint(pts[valid]).astype(int)
        supports[i] = float(np.mean(mask[p[:, 1], p[:, 0]] > 0))
    return supports


def validate_geometry(frame, corners, partial=False):
    """Reject a rectangle without independent interior paint support.

    Support is an image-space diagnostic, not calibrated metric accuracy.
    """
    corners = np.asarray(corners, np.float32)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        return None
    if not cv2.isContourConvex(corners) or abs(cv2.contourArea(corners)) < .035 * np.prod(frame.shape[:2]):
        return None
    try:
        matrix = cv2.getPerspectiveTransform(corners, WORLD)
        h = CourtHomography(matrix)
        if not np.isfinite(matrix).all():
            return None
        # Reject a projective pole crossing the court (even for partial views).
        denominators = np.column_stack((WORLD, np.ones(4))) @ h.Hinv[2]
        if np.min(abs(denominators)) < 1e-9 or np.min(denominators) * np.max(denominators) <= 0:
            return None
        support = _paint_support(frame, h)
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        return None
    def good(i, minimum):
        return support.get(i) is not None and support[i] >= minimum
    if not (good(5, .45) and good(6, .45)):
        return None
    if partial:
        if not (good(1, .45) and good(3, .45)):
            return None
    elif not (all(good(i, .45) for i in range(4)) and
              (good(7, .40) or good(8, .40))):
        return None
    values = [v for v in support.values() if v is not None]
    return dict(corners=corners.tolist(), H=matrix.tolist(),
                paint_support={str(k): v for k, v in support.items()},
                support_score=float(np.mean(values)), coverage="partial" if partial else "full")


def detect_geometry(frame, allow_overhead=True):
    """Try existing court detectors with per-video image evidence, including rotated views."""
    height, width = frame.shape[:2]
    for rotations in (0, 1, 2, 3):
        image = np.ascontiguousarray(np.rot90(frame, rotations))
        candidates = []
        detectors = [("perspective", detect_court_from_lines)]
        if allow_overhead:
            detectors.append(("overhead", detect_top_court))
        for view, detector in detectors:
            candidate = detector(image)
            if candidate is None:
                continue
            corners = np.asarray(candidate.corners, np.float32)
            x, y = corners.T.copy()
            if rotations == 1:
                corners = np.column_stack((width - 1 - y, x))
            elif rotations == 2:
                corners = np.column_stack((width - 1 - x, height - 1 - y))
            elif rotations == 3:
                corners = np.column_stack((y, height - 1 - x))
            partial = bool(candidate.supports.get("side_on"))
            result = validate_geometry(frame, corners, partial)
            if result is not None:
                result.update(view=view, orientation="side_on" if partial else "baseline",
                              rotation=rotations, source="video_paint_estimate")
                candidates.append(result)
        if candidates:
            return max(candidates, key=lambda c: c["support_score"])
    return None


def _aligned(previous, current):
    """Keep the arbitrary A/B court orientation consistent across refreshes."""
    if previous is None:
        return current
    a = np.asarray(previous["corners"], np.float32)
    b = np.asarray(current["corners"], np.float32)
    alternatives = (b, b[[1, 0, 3, 2]], b[[3, 2, 1, 0]], b[[2, 3, 0, 1]])
    b = min(alternatives, key=lambda c: np.linalg.norm(c-a, axis=1).mean())
    current = dict(current, corners=b.tolist(), H=cv2.getPerspectiveTransform(b, WORLD).tolist())
    return current


class GeometryMemory:
    """Bounded court hold and jitter smoothing, independent of ball scenes."""

    def __init__(self, fps, hold_s=2., alpha=.2):
        if not math.isfinite(hold_s) or hold_s < 0 or not 0 < alpha <= 1:
            raise ValueError("Invalid court hold duration or smoothing weight")
        self.fps, self.hold_s, self.alpha = fps, hold_s, alpha
        self.current = None
        self.observed = None
        self.pending = None
        self.epoch = 0

    def update(self, found, frame, scene):
        if found is not None:
            found = _aligned(self.current, found)
            if self.current is not None:
                a = np.asarray(self.current["corners"], np.float32)
                b = np.asarray(found["corners"], np.float32)
                tolerance = max(3., .015*np.linalg.norm(np.ptp(a, axis=0)))
                if np.linalg.norm(a-b, axis=1).max() > tolerance:
                    # A single Hough jump cannot replace the last reliable court.
                    consistent = (self.pending is not None and
                                  np.linalg.norm(np.asarray(self.pending["corners"])-b, axis=1).max() <= tolerance)
                    self.pending = found
                    if not consistent:
                        found = None
                    else:
                        self.epoch += 1
                        self.pending = None
                else:
                    b = a + self.alpha*(b-a)
                    found = dict(found, corners=b.tolist(), H=cv2.getPerspectiveTransform(b, WORLD).tolist())
                    self.pending = None
            if found is not None:
                self.current = dict(found, scene=scene, geometry_epoch=self.epoch,
                                    observed_frame=frame, held=False)
                self.observed = frame
        else:
            self.pending = None
        if self.current is None or frame-self.observed > self.hold_s*self.fps:
            return None
        held = frame != self.observed
        return dict(self.current, scene=scene, held=held,
                    coverage="held" if held else self.current["coverage"])


def geometry_at(snapshots, frame, fps, keys=None):
    """Use bracketed geometry, including explicit bounded holds; respect gaps and epochs."""
    keys = sorted(snapshots) if keys is None else keys
    i = bisect.bisect_right(keys, frame) - 1
    if i < 0:
        return None
    first = snapshots[keys[i]]
    if first is None or frame - keys[i] > max(1, round(.5*fps)):
        return None
    if frame == keys[i]:
        return first
    if i+1 >= len(keys):
        return None
    last = snapshots[keys[i+1]]
    if last is None or last["scene"] != first["scene"] or last["view"] != first["view"] or last.get("geometry_epoch", 0) != first.get("geometry_epoch", 0):
        return None
    if keys[i+1]-keys[i] > max(1, round(.5*fps)):
        return None
    a, b = np.asarray(first["corners"], np.float32), np.asarray(last["corners"], np.float32)
    if np.linalg.norm(a-b, axis=1).max() > max(3., .015*np.linalg.norm(np.ptp(a, axis=0))):
        return None
    alpha = (frame-keys[i])/(keys[i+1]-keys[i])
    corners = a+(b-a)*alpha
    return dict(first, corners=corners.tolist(),
                H=cv2.getPerspectiveTransform(corners, WORLD).tolist(),
                held=bool(first.get("held") or last.get("held")),
                coverage=("held" if first.get("held") or last.get("held") else
                          "partial" if "partial" in (first["coverage"], last["coverage"]) else "full"))


def _fit_measured_leg(times, xy, tolerance_floor=2.):
    """Small deterministic consensus fit; keep at least three measured inliers."""
    velocity, intercept = np.polyfit(times, xy, 1)
    residual = np.linalg.norm(xy-(times[:, None]*velocity+intercept), axis=1)
    if np.max(residual) <= max(tolerance_floor, .25*np.linalg.norm(velocity)):
        return velocity, intercept, residual, np.ones(len(times), dtype=bool)
    best = None
    for left, right in itertools.combinations(range(len(times)), 2):
        velocity = (xy[right]-xy[left])/(times[right]-times[left])
        intercept = xy[left]-times[left]*velocity
        tolerance = max(tolerance_floor, .25*np.linalg.norm(velocity))
        mask = np.linalg.norm(xy-(times[:, None]*velocity+intercept), axis=1) <= tolerance
        if mask.sum() < max(3, math.ceil(.6*len(times))):
            continue
        velocity, intercept = np.polyfit(times[mask], xy[mask], 1)
        residual = np.linalg.norm(xy-(times[:, None]*velocity+intercept), axis=1)
        if np.max(residual[mask]) > max(tolerance_floor, .25*np.linalg.norm(velocity)):
            continue
        score = (int(mask.sum()), -float(np.mean(residual[mask]**2)))
        if best is None or score > best[0]:
            best = score, velocity, intercept, residual, mask
    return None if best is None else best[1:]


def fit_bounce_candidates(points, fps, overhead=False, *, image_width=1280, max_missing=4, leg_points=3, diagnostics=None,
                          adaptive_windows=False, trace=None, allow_image_support=False, size_aware=False):
    """Find a measured two-leg impulse, not an interpolated or predicted extremum.

    Fits in image space. A racket strike can resemble an impact, so this is a
    candidate only. At overhead angles a sharp slowdown may be observable.
    """
    if (not math.isfinite(fps) or fps <= 0 or not math.isfinite(image_width) or image_width <= 0
            or max_missing < 0 or leg_points < 3):
        raise ValueError("Invalid FPS, image width, missing-frame limit or leg size")
    counts = diagnostics if diagnostics is not None else {}
    window_trace = None
    def count(reason):
        counts[reason] = counts.get(reason, 0) + 1
        if window_trace is not None and reason != "windows":
            window_trace["reason"] = reason
            if trace is not None:
                trace.append(dict(window_trace))
    count("calls")
    measured = [p for p in points if p.get("state") == "det" or
                (allow_image_support and p.get("state") == "image_det")]
    counts["ignored_unmeasured"] = counts.get("ignored_unmeasured", 0) + len(points)-len(measured)
    points = measured
    if len(points) < 6:
        count("insufficient_points")
    scale = image_width/1280.
    results = []
    for i in range(3, len(points)-2):
        sizes = [(min(i, leg_points), min(len(points)-i, leg_points))]
        if adaptive_windows:
            full_left, full_right = sizes[0]
            sizes += [(left, right) for left in range(3, full_left+1)
                      for right in range(3, full_right+1)
                      if (left, right) != sizes[0] and (left == full_left or right == full_right)]
        parent_reason = None
        for variant, (left, right) in enumerate(sizes):
            if variant:
                if parent_reason is None:
                    parent_reason = window_trace["reason"]
                # Shorter fits repair missing/contaminated support. They must not
                # bypass a physically implausible impulse, smooth flight or low speed.
                if parent_reason not in {"segment_or_scene", "frame_gap", "timestamps_or_span",
                                         "fit_support", "intersection_outside_gap"}:
                    break
            count("windows")
            s = points[i-left:i+right]
            split = left
            anchor = split-1
            window_trace = dict(overhead=overhead, frames=[p["f"] for p in s],
                                bracket_frames=[s[anchor]["f"], s[split]["f"]],
                                leg_sizes=[left, right])
            if len({(p["seg"], p.get("scene", 0), p.get("geometry_epoch", 0)) for p in s}) != 1:
                count("segment_or_scene")
                continue
            if any(p.get("state") == "image_det" for p in s) and sum(p.get("state") == "det" for p in s) < 2:
                count("model_anchors")
                continue
            frames = np.asarray([p["f"] for p in s], float)
            if not np.isfinite(frames).all() or np.any(np.diff(frames) <= 0) or np.max(np.diff(frames)) > max_missing+1:
                count("frame_gap")
                continue
            times = np.asarray([p.get("t", p["f"]/fps) for p in s], float)
            if (not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or max(np.diff(times)) > (max_missing+1)/fps + 1e-6
                    or times[-1]-times[0] > max(.40, (5+max_missing)/fps) + 1e-6):
                count("timestamps_or_span")
                continue
            t = (times-times[anchor])*60.
            xy = np.asarray([[p["x"], p["y"]] for p in s], float)/scale
            if not np.isfinite(xy).all():
                count("nonfinite_coordinates")
                continue
            model_radii = [p["radius_px"]/scale for p in s if p.get("state") == "det" and p.get("radius_px") is not None]
            size_reference = float(np.median(model_radii)) if size_aware and len(model_radii) >= 2 else 0.
            position_tolerance = max(2., .5*size_reference)
            window_trace["position_tolerance_reference"] = position_tolerance
            incoming = _fit_measured_leg(t[:split], xy[:split], position_tolerance)
            outgoing = _fit_measured_leg(t[split:], xy[split:], position_tolerance)
            if incoming is None or outgoing is None:
                count("fit_support")
                continue
            vin, a, rin, inliers_in = incoming
            vout, b, rout, inliers_out = outgoing
            inliers = np.concatenate((inliers_in, inliers_out))
            if variant and inliers.sum() < max(7, 2*leg_points-1):
                count("adaptive_support")
                continue
            speed, out = np.linalg.norm(vin), np.linalg.norm(vout)
            window_trace.update(vin_reference=vin.tolist(), vout_reference=vout.tolist(),
                                inlier_frames=np.asarray([p["f"] for p in s])[inliers].tolist())
            if min(speed, out) < .5 or speed < 1.5:
                count("low_speed")
                continue
            impulse = vin-vout
            if overhead:
                if not (.25 < out/speed < .83 and np.dot(vin, vout)/(speed*out) > .87):
                    count("overhead_shape")
                    continue
            else:
                checks = dict(incoming_down=bool(vin[1] > .65),
                              vertical_slowdown=bool(vout[1] < vin[1]*.65),
                              vertical_impulse=bool(impulse[1] > max(.85, .28*speed)),
                              horizontal_impulse=bool(abs(impulse[0]) < max(1.5, .55*speed)))
                window_trace["side_checks"] = checks
                if not all(checks.values()):
                    count("side_impulse")
                    continue
            tau = -float(np.dot(a-b, impulse))/max(1e-9, float(np.dot(impulse, impulse)))
            window_trace.update(intersection_reference=tau, gap_reference=float(t[split]))
            if not 0 <= tau <= t[split]:
                count("intersection_outside_gap")
                continue
            pin, pout = a+tau*vin, b+tau*vout
            miss = float(np.linalg.norm(pin-pout))
            residual = np.concatenate((rin, rout))[inliers]
            if miss > max(2.5, .45*speed, 1.5*size_reference) or max(residual) > max(position_tolerance, .25*speed):
                count("fit_residual")
                continue
            supported_t, supported_xy = t[inliers], xy[inliers]
            smooth = np.column_stack([np.polyval(np.polyfit(supported_t, supported_xy[:, axis], 2), supported_t)
                                      for axis in (0, 1)])
            smooth_error = float(np.mean(np.sum((supported_xy-smooth)**2, axis=1)))
            split_error = float(np.mean(residual**2))
            if smooth_error < 1.5*split_error+.25:
                count("smooth_flight")
                continue
            frame = float(np.interp(tau, t, frames))
            centre = (pin+pout)/2
            radii = [p["radius_px"] for p, supported in zip(s, inliers) if supported and p.get("radius_px") is not None]
            radius = float(np.median(radii)) if len(radii) >= 3 else None
            results.append(dict(frame_exact=frame, frame=round(frame), t=float(times[anchor]+tau/60.),
                                ball_center_px=(centre*scale).tolist(), radius_px=radius, scene=s[0].get("scene", 0),
                                ground_evidence="measured_flight_impulse", ground_contact="candidate",
                                window_policy="adaptive" if variant else "full",
                                leg_sizes=[left, right], parent_rejection=parent_reason,
                                fit_residual_px=scale*max(miss/2, float(max(residual))),
                                evidence_frames=frames[inliers].astype(int).tolist(),
                                rejected_frames=frames[~inliers].astype(int).tolist(),
                                missing_frames=int(np.sum(np.diff(frames)-1)),
                                strength=smooth_error/(split_error+.25)))
            window_trace.update(frame_exact=frame, strength=results[-1]["strength"])
            count("accepted")
    return results


def collect_contacts(points, shadows, snapshots, fps, *, image_width=1280, max_missing=4, leg_points=3, diagnostics=None,
                     adaptive_windows=False, trace=None, curved_fit=False, people=None, candidate_frames=None,
                     allow_image_support=False, size_aware=False):
    by_scene = {}
    for p in points:
        by_scene.setdefault(p["scene"], []).append(p)
    candidates = []
    for scene, group in by_scene.items():
        # The actual court at the event decides which trajectory hypothesis is applicable.
        for overhead in (False, True):
            for e in fit_bounce_candidates(group, fps, overhead, image_width=image_width,
                                           max_missing=max_missing, leg_points=leg_points, diagnostics=diagnostics,
                                           adaptive_windows=adaptive_windows, trace=trace, allow_image_support=allow_image_support, size_aware=size_aware):
                g = geometry_at(snapshots, e["frame_exact"], fps)
                if g is not None and g["scene"] != scene:
                    g = None
                if g is None and overhead:
                    continue
                if g is not None and (g["view"] == "overhead") != overhead:
                    continue
                candidates.append(e)
        if curved_fit:
            from .curved_bounce import curved_bounce_candidates
            for event in curved_bounce_candidates(group, fps, image_width=image_width,
                                                  max_missing=max_missing, diagnostics=diagnostics, allow_image_support=allow_image_support):
                g = geometry_at(snapshots, event["frame_exact"], fps)
                if g is not None and g["view"] == "overhead":
                    continue
                candidates.append(event)
        measured = {p["f"]: p for p in group if p["state"] == "det"}
        for f, p in measured.items():
            for delta in sorted({1, max(2, round(.07*fps))}):
                before, after = measured.get(f-delta), measured.get(f+delta)
                if before is None or after is None or not before["seg"] == p["seg"] == after["seg"]:
                    continue
                if shadow_contact_evidence([shadows.get(k) for k in (f-delta,f,f+delta)]) != "confirmed":
                    continue
                near = min((e for e in candidates if e["scene"] == scene and abs(e["frame_exact"]-f) <= max(2, .08*fps)),
                           key=lambda e: abs(e["frame_exact"]-f), default=None)
                if near is not None:
                    near.update(ground_evidence="flight_impulse_and_shadow", ground_contact="shadow_supported")
                else:
                    candidates.append(dict(frame_exact=float(f), frame=f, t=p["t"], scene=scene,
                                           ball_center_px=[p["x"],p["y"]], radius_px=p.get("radius_px"),
                                           ground_contact="shadow_supported", ground_evidence="shadow_convergence",
                                           fit_residual_px=None, strength=0.))
                break
    if candidate_frames is not None:
        candidate_frames.update(round(e["frame_exact"]) for e in candidates)
    # Prefer actual evidence, then the better of overlapping fits.
    selected = []
    for e in sorted(candidates, key=lambda e: (e["ground_contact"] == "shadow_supported", e["strength"]), reverse=True):
        if people is not None:
            from .contact_context import upper_body_overlap
            context = people.get(round(e["frame_exact"]), [])
            if upper_body_overlap(e["ball_center_px"], context, e.get("radius_px")):
                if diagnostics is not None:
                    diagnostics["person_overlap"] = diagnostics.get("person_overlap", 0)+1
                continue
        if any(e["scene"] == old["scene"] and abs(e["t"]-old["t"]) < .12 for old in selected):
            continue
        g = geometry_at(snapshots, e["frame_exact"], fps)
        if g is not None and g["scene"] != e["scene"]:
            g = None
        x, y = e["ball_center_px"]
        radius = e["radius_px"]
        e.update(contact_px=None, court_xy_estimate_m=None, needs_review=True,
                 court_status="unavailable" if g is None else g["coverage"])
        if g is not None:
            # Bottom of measured ball box is only an image approximation in
            # conventional views. No 3D/radius correction is claimed.
            if g["view"] == "perspective" and radius is not None:
                # Infer approximate image-down direction from image rotation.
                dx, dy = ((0,1), (-1,0), (0,-1), (1,0))[g["rotation"]]
                e["contact_px"] = [x+dx*radius, y+dy*radius]
                e["point_method"] = "ball_box_bottom_proxy"
            elif g["view"] == "overhead":
                e["contact_px"] = [x, y]
                e["point_method"] = "overhead_center_proxy"
            if e["contact_px"] is not None:
                h = CourtHomography(g["H"])
                q = h.image_to_court([e["contact_px"]])[0]
                if np.isfinite(q).all() and -COURT_W <= q[0] <= 2*COURT_W and -COURT_L <= q[1] <= 2*COURT_L:
                    e["court_xy_estimate_m"] = q.tolist()
        selected.append(e)
    return sorted(selected, key=lambda e: e["t"])


class MeasuredDetector(BallDetector):
    def _predict(self, frame, imgsz):
        kw = dict(imgsz=imgsz, conf=self.conf, verbose=False, max_det=10, classes=self.classes)
        if self.half:
            kw["half"] = True
        if self.device:
            kw["device"] = self.device
        out = []
        for box in self.model.predict(frame, **kw)[0].boxes:
            x1,y1,x2,y2 = box.xyxy[0].tolist()
            x,y = (x1+x2)/2,(y1+y2)/2
            out.append((x,y,float(box.conf[0])))
            conf = float(box.conf[0])
            if conf >= self.radius_scores.get((x, y), -1.):
                self.radii[(x,y)] = max(.5, min(x2-x1,y2-y1)/2)
                self.radius_scores[(x,y)] = conf
        return out

    def model_candidates(self, frame):
        self.radii, self.radius_scores = {}, {}
        return super().model_candidates(frame)

    def _tile_candidates(self, frame):
        h, w = frame.shape[:2]
        tw = min(w, max(32, round(w*(.5+self.tile_overlap/2))))
        th = min(h, max(32, round(h*(.5+self.tile_overlap/2))))
        if tw == w and th == h:
            return []
        candidates = []
        radii, scores = dict(self.radii), dict(self.radius_scores)
        for x, y in sorted(set((x, y) for x in (0, w-tw) for y in (0, h-th))):
            self.radii, self.radius_scores = {}, {}
            found = self._predict(frame[y:y+th, x:x+tw], self.tile_imgsz)
            for px, py, conf in found:
                point = (float(px+x), float(py+y))
                candidates.append((*point, conf))
                if conf >= scores.get(point, -1.):
                    radii[point] = self.radii[(px, py)]
                    scores[point] = conf
        self.radii, self.radius_scores = radii, scores
        return candidates


def analyze_video(video, model, output, device=None, max_frames=0, allow_generic=False, court_only=False):
    from .config import load_config, resolve

    cfg = load_config()["analyze"]
    model = Path(model) if model else resolve(cfg["ball_model"])
    if not court_only and not model.is_file() and not allow_generic:
        raise FileNotFoundError(f"Ball weights not found: {model}. Supply --model or explicitly use --allow-generic.")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    points, shadows, snapshots = [], {}, {}
    f, scene, previous, previous_small, current, last = 0, 0, None, None, None, -1
    last_time = -1.
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")
        detector = None if court_only else MeasuredDetector(model, cfg["ball_imgsz"], cfg["ball_conf"], device, allow_generic=allow_generic)
        if detector is not None:
            detector.configure_ball_search(cfg)
        tracker = BallTracker(**cfg["tracker"])
        settings = cfg.get("video_bounce", {})
        memory = GeometryMemory(fps, hold_s=settings.get("court_hold_s", 2.))
        interval = max(1, round(.5*fps))
        while not max_frames or f < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            time = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(time) or time <= last_time:
                time = max(f/fps, last_time+1/fps)
            last_time = time
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64,36)).astype(float)
            cut = previous_small is not None and np.mean(abs(small-previous_small)) > 25
            previous_small = small
            if cut:
                scene += 1
                tracker = BallTracker(**cfg["tracker"])
                current = None
                memory = GeometryMemory(fps, hold_s=settings.get("court_hold_s", 2.))
                previous = None
                last = -1
            if cut or f % interval == 0:
                found = detect_geometry(frame, allow_overhead=False)
                current = memory.update(found, f, scene)
                snapshots[f] = current
            if current is not None and f-current["observed_frame"] > memory.hold_s*fps:
                current = None
                snapshots[f] = None
            if detector is not None and (previous is None or not np.array_equal(frame, previous)):
                if last >= 0 and f-last > max(2, round(.05*fps)):
                    # Do not connect tracks across a frozen segment.
                    scene += 1
                    tracker = BallTracker(**cfg["tracker"])
                    if current is not None:
                        current = dict(current, scene=scene)
                    snapshots[f] = current
                tracker.set_frame_size(frame.shape[1],frame.shape[0])
                tracker.set_court_hint(current.get("corners") if current else None)
                p = tracker.update(f, detector(frame), dt=max(1,f-last) if last >= 0 else 1)
                last = f
                if p is not None and p["state"] == "det":
                    p.update(t=time, scene=scene, geometry_epoch=memory.epoch, radius_px=detector.radii.get((p["x"],p["y"])))
                    points.append(p)
                    shadows[f] = ball_shadow(frame, [p["x"],p["y"]])
            previous = frame
            f += 1
    finally:
        cap.release()
    if not f:
        raise ValueError("No readable video frames")
    # No future observation beyond the last frame: don't extrapolate.
    if (f-1) not in snapshots:
        found = detect_geometry(previous, allow_overhead=False)
        snapshots[f-1] = memory.update(found, f-1, scene)
    diagnostics = {}
    events = collect_contacts(points, shadows, snapshots, fps, image_width=previous.shape[1],
                              max_missing=settings.get("max_missing_frames", 4),
                              leg_points=settings.get("leg_points", 4), diagnostics=diagnostics,
                              adaptive_windows=settings.get("adaptive_windows", True))
    diagnostics["selected_contacts"] = len(events)
    result = dict(video=str(video), fps=fps, frames=f, model=detector.note if detector is not None else "court_only",
                  court_status="detected" if any(snapshots.values()) else "not_detected",
                  court_projections=snapshots, ball=points, contacts=events,
                  bounce_diagnostics=diagnostics, image_size=[previous.shape[1], previous.shape[0]],
                  bounce_settings=dict(court_hold_s=memory.hold_s,
                                       max_missing_frames=settings.get("max_missing_frames", 4),
                                       leg_points=settings.get("leg_points", 4),
                                       adaptive_windows=settings.get("adaptive_windows", True)),
                  note="All contact points and court coordinates are unvalidated estimates; no IN/OUT.")
    if detector is not None and settings.get("quality_mode", False):
        from .enhance_bounces import enhance_contacts
        quality_device = device or cfg.get("device") or "cpu"
        result, _ = enhance_contacts(result, device=quality_device)
    (output/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    render_video(video, output/"annotated.mp4", result)
    return result


def render_video(video, output, result):
    cap = cv2.VideoCapture(str(video))
    writer = None
    try:
        points = {p["f"]:p for p in result["ball"]}
        contacts = {}
        for e in result["contacts"]:
            contacts.setdefault(e["frame"], []).append(e)
        fps = result["fps"]
        keys = sorted(result["court_projections"])
        for f in range(result["frames"]):
            ok, image = cap.read()
            if not ok:
                raise IOError("Video ended during rendering")
            if writer is None:
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (image.shape[1],image.shape[0]))
                if not writer.isOpened():
                    raise IOError("Cannot create annotated MP4")
            g = geometry_at(result["court_projections"], f, fps, keys)
            if g is not None:
                h = CourtHomography(g["H"])
                # Clip segments before integer conversion for partial courts.
                for a,b in court_segments():
                    xy = h.court_to_image([a,b])
                    if np.isfinite(xy).all() and np.max(abs(xy)) < 1e6:
                        ok,p1,p2 = cv2.clipLine((0,0,image.shape[1],image.shape[0]),
                                               tuple(np.rint(xy[0]).astype(int)),tuple(np.rint(xy[1]).astype(int)))
                        if ok:
                            cv2.line(image,p1,p2,(0,255,255),2,cv2.LINE_AA)
            status = "COURT ESTIMATE" if g is not None else "COURT UNAVAILABLE"
            cv2.putText(image,status,(15,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
            p = points.get(f)
            if p:
                color = (0,165,255) if p.get("state") == "image_det" else (0,255,0)
                cv2.circle(image,(round(p["x"]),round(p["y"])),max(4,round(p["radius_px"] or 4)),color,2)
            # Keep a short marker on the same scene, never across a cut.
            for k in range(max(0,f-round(.30*fps)),f+1):
                for e in contacts.get(k,[]):
                    if k != f and (g is None or g["scene"] != e["scene"]):
                        continue
                    xy = e["contact_px"] or e["ball_center_px"]
                    x,y = map(round,xy)
                    cv2.drawMarker(image,(x,y),(0,0,255),cv2.MARKER_CROSS,20,2)
                    label = "BOUNCE EST." if e["contact_px"] else "POSSIBLE IMPACT (CENTER)"
                    cv2.putText(image,label,(max(0,x-80),max(48,y-12)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),2)
            writer.write(image)
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", help="Path to trained ball YOLO weights")
    parser.add_argument("--output", default="outputs/video_bounce")
    parser.add_argument("--device")
    parser.add_argument("--court-only", action="store_true", help="Detect court without loading ball weights")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--allow-generic", action="store_true", help="Explicit low-accuracy COCO fallback")
    args = parser.parse_args()
    result = analyze_video(args.video,args.model,args.output,args.device,args.max_frames,args.allow_generic,args.court_only)
    print(f"Court: {result['court_status']} | candidates: {len(result['contacts'])} | {args.output}")


if __name__ == "__main__":
    main()
