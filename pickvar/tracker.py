"""Theo dõi bóng: Kalman 2D + cổng liên kết + lọc vật đứng yên + nội suy khi mất bóng."""
from __future__ import annotations
import math

import numpy as np


class PlayerTracker:
    """Associate detections globally and bridge short gaps using optical flow.
    max_missed counts detector calls, not video frames. Predicted boxes carry
    no anatomical keypoint confidence and expire instead of persisting forever.
    """

    def __init__(self, max_missed=8, new_track_conf=0.3, max_players=None, hold_missed=0):
        self.max_missed = max_missed
        self.new_track_conf = new_track_conf
        self.max_players = max_players
        self.hold_missed = hold_missed
        self.tracks = {}
        self.next_id = 1
        self.previous_gray = None
        self.skip_flow_when_observed = False

    def _can_skip_flow(self,tid,detections):
        if not self.skip_flow_when_observed:return False
        def iou(a,b):
            a,b=np.asarray(a),np.asarray(b)
            inter=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
            return inter/max(1.,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter)
        track=self.tracks[tid];box=track["person"]["bbox"]
        choices=[d for d in detections if d.get("conf",1.)>=self.new_track_conf and
                 (d.get("player_candidate") is not False or track.get("court_player")) and iou(box,d["bbox"])>.55]
        if len(choices)!=1:return False
        return not any(other!=tid and iou(t["person"]["bbox"],choices[0]["bbox"])>.15 for other,t in self.tracks.items())

    def update(self, frame, detections):
        import cv2
        from scipy.optimize import linear_sum_assignment

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        ids = list(self.tracks)
        predicted = []
        flow_ok = []
        for tid in ids:
            track = self.tracks[tid]
            box = np.array(track['person']['bbox'], dtype=float)
            moved = False
            if self.previous_gray is not None and self.previous_gray.shape == gray.shape and not self._can_skip_flow(tid,detections):
                x1, y1, x2, y2 = np.rint(box).astype(int)
                # LK needs the player's neighborhood, not a separate full-HD
                # pyramid for every slot. Keep original pixels in this ROI.
                pad=max(32,int(max(x2-x1,y2-y1)*1.5))
                left,top=max(0,x1-pad),max(0,y1-pad)
                right,bottom=min(width,x2+pad),min(height,y2+pad)
                previous_roi=self.previous_gray[top:bottom,left:right]
                current_roi=gray[top:bottom,left:right]
                mask=np.zeros_like(previous_roi)
                # Keep court lines and background corners near the box edge
                # from dominating a small overhead player's optical flow.
                inset_x, inset_y = int((x2 - x1) * .1), int((y2 - y1) * .1)
                mask[max(0, y1-top + inset_y):min(mask.shape[0], y2-top - inset_y),
                     max(0, x1-left + inset_x):min(mask.shape[1], x2-left - inset_x)] = 255
                pts = cv2.goodFeaturesToTrack(previous_roi, 30, .02, 3, mask=mask) if mask.size else None
                if pts is not None and len(pts) >= 3:
                    nxt, status, _ = cv2.calcOpticalFlowPyrLK(previous_roi, current_roi, pts, None)
                    if nxt is not None:
                        back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(current_roi, previous_roi, nxt, None)
                        if back is not None:
                            good = (status.ravel() == 1) & (reverse_status.ravel() == 1)
                            good &= np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.5
                            if good.sum() >= 3:
                                shifts = (nxt - pts).reshape(-1, 2)[good]
                                active = np.linalg.norm(shifts, axis=1) > .5
                                if active.sum() >= 3:
                                    shifts = shifts[active]
                                dx, dy = np.median(shifts, axis=0)
                                if np.hypot(dx, dy) < max(30, np.linalg.norm(box[2:] - box[:2])):
                                    box += [dx, dy, dx, dy]
                                    moved = True
            predicted.append(box)
            flow_ok.append(moved)

        matches = {}
        if ids and detections:
            cost = np.full((len(ids), len(detections)), 1e6)
            for i, box in enumerate(predicted):
                size = max(box[2:] - box[:2])
                gate = max(30, size * 1.5)
                for j, person in enumerate(detections):
                    if person.get('player_candidate') is False and not self.tracks[ids[i]].get('court_player'):
                        continue
                    previous_scene = self.tracks[ids[i]]['person'].get('scene_xy')
                    observed_scene = person.get('scene_xy')
                    if previous_scene is not None and observed_scene is not None:
                        if np.linalg.norm(np.asarray(previous_scene)-observed_scene) > .25:
                            continue
                    other = np.asarray(person['bbox'])
                    ratio = np.prod(other[2:] - other[:2]) / max(1, np.prod(box[2:] - box[:2]))
                    distance = np.linalg.norm((box[:2] + box[2:] - other[:2] - other[2:]) / 2)
                    if distance <= gate and .25 <= ratio <= 4:
                        cost[i, j] = distance / gate + .1 * abs(np.log(ratio)) + .2 * (1 - person.get('conf', 1.))
            rows, cols = linear_sum_assignment(cost)
            matches = {int(i): int(j) for i, j in zip(rows, cols) if cost[i, j] < 1e6}

        result = []
        for i, tid in enumerate(ids):
            track = self.tracks[tid]
            if i in matches:
                person = dict(detections[matches[i]], id=tid, state='det')
                track['court_player'] = track.get('court_player', False) or person.get('court_player', False)
                person['court_player'] = track['court_player']
                # Weak detections may cover a court line or an old overlay as
                # well as the player. Keep a supported motion box when that
                # weak measurement would abruptly change its size/position.
                observed_box = np.asarray(person['bbox'])
                estimated = predicted[i]
                jump = np.linalg.norm((observed_box[:2] + observed_box[2:] - estimated[:2] - estimated[2:]) / 2)
                size = max(estimated[2:] - estimated[:2])
                if person.get('conf', 1.) < self.new_track_conf and flow_ok[i] and jump > size * .3:
                    person.update(bbox=estimated.tolist(), state='pred',
                                  kpts=[[0., 0., 0.] for _ in range(17)])
                track.update(person=person, missed=0, unsupported=0)
                result.append(person)
            else:
                track['missed'] += 1
                if track['missed'] > self.max_missed:
                    del self.tracks[tid]
                    continue
                box = predicted[i]
                box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
                box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
                person = dict(track['person'], bbox=box.tolist(), state='pred', conf=0.0, image_supported=bool(flow_ok[i]),
                              kpts=[[0., 0., 0.] for _ in range(17)])
                track['person'] = person
                track['unsupported'] = 0 if flow_ok[i] else track.get('unsupported', 0) + 1
                # A single failed flow estimate should not erase a confirmed
                # person. Hold briefly, then hide it if image support stays lost.
                supported = flow_ok[i] or track['unsupported'] <= self.hold_missed
                if supported and box[2] > box[0] and box[3] > box[1]:
                    result.append(person)

        used = set(matches.values())
        for j, detection in sorted(enumerate(detections), key=lambda item: item[1].get('conf', 1.), reverse=True):
            if j in used or detection.get('conf', 1.) < self.new_track_conf:
                continue
            if detection.get('player_candidate') is False:
                continue
            if self.max_players is not None and len(self.tracks) >= self.max_players:
                # A lost slot must not block an actually observed player for
                # seconds when received frames are sparse. Preserve all slots
                # with fresh detections or image-supported optical flow.
                stale=[tid for tid,t in self.tracks.items() if
                       t.get('missed',0)>max(2,self.hold_missed) and t.get('unsupported',0)>self.hold_missed]
                if not getattr(self,'prefer_observed_slots',False) or not stale:break
                retired=max(stale,key=lambda tid:self.tracks[tid]['missed'])
                del self.tracks[retired]
                result=[p for p in result if p['id']!=retired]
            tid = self.next_id
            self.next_id += 1
            person = dict(detection, id=tid, state='det')
            self.tracks[tid] = {'person': person, 'missed': 0, 'unsupported': 0,
                                'court_player': person.get('court_player', False)}
            result.append(person)
        self.previous_gray = gray
        return result


class Kalman2D:
    """Trạng thái [x, y, vx, vy], đơn vị pixel & frame (dt = 1)."""

    def __init__(self, x, y, q=4.0, r=2.0):
        self.s = np.array([x, y, 0.0, 0.0], dtype=float)
        self.P = np.diag([r * r, r * r, 400.0, 400.0])
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.Q = q * np.array([[.25, 0, .5, 0], [0, .25, 0, .5], [.5, 0, 1, 0], [0, .5, 0, 1]], float)
        self.Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        self.R = np.eye(2) * r * r

    def predict(self,dt=1.):
        self.F[0,2]=self.F[1,3]=dt
        self.s = self.F @ self.s
        self.P = self.F @ self.P @ self.F.T + self.Q*max(1.,dt*dt)
        return self.s[:2].copy()

    def update(self, z):
        z = np.asarray(z, float)
        S = self.Hm @ self.P @ self.Hm.T + self.R
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.s = self.s + K @ (z - self.Hm @ self.s)
        self.P = (np.eye(4) - K @ self.Hm) @ self.P

    @property
    def pos(self):
        return self.s[:2].copy()


class BallTracker:
    """Gọi update(frame_idx, detections) cho từng frame. detections = [(cx, cy, conf), ...]."""

    def __init__(self, gate_px=80, max_missed=10, static_thresh=25, q=4.0, r=2.0, cell=8, gate_reference_px=1280, prefer_motion_on_acquire=False, acquire_confirm=0, min_candidate_conf=0., acquire_min_conf=0., acquire_max_gap=1., far_acquire=False, **_):
        self.gate_px, self.max_missed, self.static_thresh = gate_px, max_missed, static_thresh
        self.base_gate_px=float(gate_px);self.gate_reference_px=max(1.,float(gate_reference_px))
        self.prefer_motion_on_acquire=prefer_motion_on_acquire
        self.acquire_confirm=int(acquire_confirm)
        self.min_candidate_conf=float(min_candidate_conf)
        self.acquire_min_conf=float(acquire_min_conf)
        self.acquire_max_gap=max(1.,float(acquire_max_gap))
        if (self.acquire_confirm not in (0, 2, 3)
                or not 0 <= self.min_candidate_conf <= 1
                or not 0 <= self.acquire_min_conf <= 1):
            raise ValueError('Invalid experimental acquisition settings')
        self._pending=[];self._pending_frame=None
        self._court_hint=None
        self._far_roi=None;self.far_acquire=bool(far_acquire)
        self._frame_shape=None
        self.q, self.r, self.cell = q, r, cell
        self.kf: Kalman2D | None = None
        self.missed = 0
        self.seg = 0
        self._static: dict[tuple[int, int], int] = {}
        self.last_measurement = None
        self.motion_measurement = None
        self.duplicate_elapsed = 0.
        self.confirmed_prefix=[]

    def set_frame_size(self,width,height):
        self.gate_px=self.base_gate_px*max(.5,min(3.,max(width,height)/self.gate_reference_px))
        self._frame_shape=(height,width)

    def set_court_hint(self,corners):
        self._court_hint=np.asarray(corners,dtype=np.float32) if corners is not None else None
        if self.far_acquire and self._frame_shape is not None:
            from .far_court_search import far_court_roi
            self._far_roi=far_court_roi(self._frame_shape,corners)

    def _in_far(self, point):
        from .far_court_search import in_far_roi
        return self.far_acquire and in_far_roi(point,self._far_roi)

    def _keep_far_pending(self,f):
        # A single missing observation can be bridged only when the pending
        # detections belong to the distant search region.
        if not (self.far_acquire and self.acquire_confirm>=2 and self._pending_frame is not None and 0 < f-self._pending_frame <= 1):
            return False
        self._pending=[p for p in self._pending if self._in_far(p[-1])]
        return bool(self._pending)

    def _start_confirmed_candidate(self, f, dets):
        """Opt-in moving tracklet acquisition, including singleton detections."""
        # Live frame timestamps are expressed in source-frame units, not
        # consecutive inference indices. Use the real interval for acquisition.
        gap=f-self._pending_frame if self._pending_frame is not None else 1.
        if self._pending_frame is None or gap<=0 or gap>max(self.acquire_max_gap,2. if self.far_acquire else 1.)+1e-6:
            self._pending = []
        self._pending_frame = f
        scale = self.gate_px / max(1.0, self.base_gate_px)
        new = []
        for d in dets:
            sample=(*d[:3],float(f))
            best, best_score = (sample,), -math.inf
            for path in self._pending:
                prev = path[-1]
                elapsed=max(1e-6,f-prev[3])
                dx, dy = (d[0]-prev[0])/elapsed, (d[1]-prev[1])/elapsed
                speed = math.hypot(dx, dy)
                far_path=self._in_far(d) and self._in_far(prev)
                if (elapsed>self.acquire_max_gap+1e-6 and not far_path) or not (.65 if far_path else 1.5)*scale <= speed <= 2.0*self.gate_px:
                    continue
                turn = 0.0
                if len(path) >= 2:
                    elapsed_prev=max(1e-6,prev[3]-path[-2][3])
                    vx = (prev[0]-path[-2][0])/elapsed_prev
                    vy = (prev[1]-path[-2][1])/elapsed_prev
                    residual = math.hypot(dx-vx, dy-vy)
                    if residual > max(12.0*scale, 1.5*math.hypot(vx, vy)):
                        continue
                    turn = residual / max(12.0*scale, speed+math.hypot(vx, vy))
                trial = (path + (sample,))[-max(self.acquire_confirm,3 if far_path else 0):]
                quality = sum(p[2] for p in trial)/len(trial) - .25*turn
                if (len(trial), quality) > (len(best), best_score):
                    best, best_score = trial, quality
            new.append(best)
        self._pending = new
        def qualifies(path):
            if len(path)<self.acquire_confirm:return False
            # Use three spatially consistent observations for weak or very
            # slow far-side acquisition. A stationary logo/jitter cannot seed.
            far_path=self._in_far(path[-1]) and all(self._in_far(p) for p in path)
            if any(p[2]<self.acquire_min_conf for p in path) and not far_path:return False
            if far_path:
                xy=np.asarray([p[:2] for p in path])
                steps=np.diff(xy,axis=0)
                speeds=np.linalg.norm(steps,axis=1)/np.diff([p[3] for p in path])
                if min(p[2] for p in path)<self.acquire_min_conf or min(speeds)<1.5*scale:
                    if len(path)<max(3,self.acquire_confirm):return False
                    length=float(np.linalg.norm(steps,axis=1).sum())
                    travel=float(np.linalg.norm(xy[-1]-xy[0]))
                    if travel<2.5*scale or travel<.8*length:return False
            return True
        confirmed = [p for p in new if qualifies(p)]
        if not confirmed:
            return None
        def score(path):
            speed = math.hypot(path[-1][0]-path[-2][0], path[-1][1]-path[-2][1])/max(1e-6,path[-1][3]-path[-2][3])
            return sum(p[2] for p in path)/len(path) + .1*min(1., speed/(15*scale))
        chosen = max(confirmed, key=score)
        result = self._start(f, chosen[-1][:3])
        # Retain the real model observations that established a moving
        # candidate, not just the last frame when confirmation arrived.
        # Sequential playback can show these, but contact evidence must not
        # treat the acquisition prefix as an established tracking segment.
        self.confirmed_prefix=[dict(f=int(k),x=x,y=y,conf=c,state='det',seg=self.seg,
                                    display_recovered=True,measurement_source='confirmed_acquisition')
                               for x,y,c,k in chosen[:-1]]
        elapsed=max(1e-6,chosen[-1][3]-chosen[-2][3])
        self.kf.s[2:] = [(chosen[-1][0]-chosen[-2][0])/elapsed, (chosen[-1][1]-chosen[-2][1])/elapsed]
        return result

    def _start_candidate(self,f,dets):
        # A stricter acquisition threshold must not discard weaker
        # measurements while an already-confirmed track is active.
        if self.acquire_min_conf:
            dets=[d for d in dets if d[2] >= self.acquire_min_conf or (self.acquire_confirm>=2 and self._in_far(d) and d[2]>=max(self.min_candidate_conf,.05))]
        if not dets:
            if self.acquire_confirm and not self._keep_far_pending(f):
                self._pending=[];self._pending_frame=None
            return None
        if self.acquire_confirm:
            return self._start_confirmed_candidate(f,dets)
        if not self.prefer_motion_on_acquire or len(dets)==1:
            return self._start(f,max(dets,key=lambda d:d[2]))
        # When several objects compete, look for motion in consecutive frames.
        # Court proximity is only a soft preference: OUT balls must survive.
        previous=self._pending if self._pending_frame is not None and 0<f-self._pending_frame<=3 else []
        dt=max(1.,f-self._pending_frame) if previous else 1.
        self._pending=list(dets);self._pending_frame=f
        if not previous:return None
        def quality(d):
            dist=min(math.hypot(d[0]-p[0],d[1]-p[1]) for p in previous)/dt
            if not 1.5<=dist<=self.gate_px*2:return -math.inf
            score=d[2]+.20*min(1.,dist/15.)
            if self._court_hint is not None and self._court_hint.shape==(4,2):
                lo=self._court_hint.min(axis=0);hi=self._court_hint.max(axis=0);pad=(hi-lo)*.20
                if np.all(np.asarray(d[:2])>=lo-pad) and np.all(np.asarray(d[:2])<=hi+pad):score+=.15
            return score
        best=max(dets,key=quality)
        return self._start(f,best) if math.isfinite(quality(best)) else None

    def _is_static(self, x, y) -> bool:
        k = (int(x // self.cell), int(y // self.cell))
        self._static[k] = self._static.get(k, 0) + 1
        return self._static[k] > self.static_thresh

    def update(self, f: int, dets, dt=1.):
        self.confirmed_prefix=[]
        if self.min_candidate_conf:
            dets=[d for d in dets if d[2] >= self.min_candidate_conf]
        # Count consecutive occupied frames, not all historical visits. Revisits
        # to a serve/contact position must not permanently blacklist the ball.
        cells = {(int(x // self.cell), int(y // self.cell)) for x, y, _ in dets}
        self._static = {key: value for key, value in self._static.items() if key in cells}
        # Count each occupied cell once, even if overlapping tiles detect it twice.
        for key in cells:self._static[key]=self._static.get(key,0)+1
        dets=[d for d in dets if self._static[(int(d[0]//self.cell),int(d[1]//self.cell))]<=self.static_thresh]
        if self.kf is None:
            if not dets:
                if not self._keep_far_pending(f):self._pending=[];self._pending_frame=None
                return None
            return self._start_candidate(f,dets)
        px, py = self.kf.predict(dt)
        speed = float(np.linalg.norm(self.kf.s[2:]))
        miss_factor = min(2.0, 1.0 + 0.5 * self.missed)
        gate = (self.gate_px + 2 * speed) * max(1., dt) * miss_factor
        if self._in_far((px,py)):
            # A full-image gate spans much of the far court; it can associate
            # a poster or another ball instead of the tiny real ball.
            scale=self.gate_px/max(1.,self.base_gate_px)
            gate=min(gate,max(14*scale, 9*scale+3.5*speed+6*scale*self.missed)*max(1.,dt))
        best, best_cost = None, math.inf
        for (x, y, c) in dets:
            d = math.hypot(x - px, y - py)
            if d <= gate:
                cost = d / gate - 0.5 * c
                if cost < best_cost:
                    best, best_cost = (x, y, c), cost
        if best is not None:
            self._pending=[];self._pending_frame=None
            velocity_before_update=self.kf.s[2:].copy()
            self.kf.update(best[:2])
            if self.last_measurement is not None:
                previous_velocity=velocity_before_update
                pf,x,y=self.motion_measurement or self.last_measurement
                displacement=np.asarray(best[:2])-[x,y]
                if np.linalg.norm(displacement)<1.5:
                    self.duplicate_elapsed+=dt
                    self.kf.s[2:]=previous_velocity if self.duplicate_elapsed<=3. else 0.
                else:
                    # Encoded duplicates do not shorten the physical flight
                    # interval and cannot multiply the next measured speed.
                    if f-pf>max(3.,dt*3):pf,x,y=self.last_measurement
                    self.kf.s[2:]=(np.asarray(best[:2])-[x,y])/max(1e-6,f-pf)
                    self.motion_measurement=(f,best[0],best[1]);self.duplicate_elapsed=0.
            self.kf.s[:2] = best[:2]
            self.last_measurement = (f, best[0], best[1])
            self.missed = 0
            return {"f": f, "x": best[0], "y": best[1], "conf": best[2], "state": "det", "seg": self.seg}
        self.missed += 1
        if self.far_acquire and self.acquire_confirm>=2 and self.missed<=self.max_missed:
            # If the ball abruptly changes direction, don't spend the entire
            # missed-frame allowance looking at a wrong trajectory. Re-seed
            # only from a separately confirmed moving sequence, never a lone
            # high-confidence detection elsewhere in the scene.
            recovered=self._start_candidate(f,dets)
            if recovered is not None:return recovered
        if self.missed > self.max_missed:
            self.kf, self.missed = None, 0
            if dets:
                return self._start_candidate(f,dets)
            return None
        x, y = self.kf.pos
        return {"f": f, "x": float(x), "y": float(y), "conf": 0.0, "state": "pred", "seg": self.seg}

    def _start(self, f, d):
        self._pending=[];self._pending_frame=None
        self.kf = Kalman2D(d[0], d[1], self.q, self.r)
        self.missed = 0
        self.seg += 1
        self.last_measurement = (f, d[0], d[1])
        self.motion_measurement=self.last_measurement;self.duplicate_elapsed=0.
        return {"f": f, "x": d[0], "y": d[1], "conf": d[2], "state": "det", "seg": self.seg}


def finalize_track(obs: list[dict], max_interp=8, min_seg_len=4) -> list[dict]:
    """Làm sạch track: thay đoạn 'pred' bằng nội suy tuyến tính giữa 2 detection (nếu đủ ngắn),
    bỏ phần dự đoán không có neo, bỏ đoạn quá ngắn (nhiễu)."""
    obs = sorted(obs, key=lambda o: o["f"])
    out: list[dict] = []
    i, n = 0, len(obs)
    while i < n:
        o = obs[i]
        if o["state"] == "det":
            out.append(dict(o))
            i += 1
            continue
        j = i
        while j < n and obs[j]["state"] == "pred" and obs[j]["seg"] == o["seg"]:
            j += 1
        prev = out[-1] if out and out[-1]["seg"] == o["seg"] else None
        nxt = obs[j] if j < n and obs[j]["state"] == "det" and obs[j]["seg"] == o["seg"] else None
        gap = j - i
        if prev is not None and nxt is not None and gap <= max_interp:
            for k in range(gap):
                a = (k + 1) / (gap + 1)
                out.append({"f": obs[i + k]["f"], "x": prev["x"] * (1 - a) + nxt["x"] * a,
                            "y": prev["y"] * (1 - a) + nxt["y"] * a, "conf": 0.0,
                            "state": "interp", "seg": o["seg"]})
        i = j
    # bỏ đoạn ngắn
    cleaned, run = [], []

    def flush():
        if len(run) >= min_seg_len:
            cleaned.extend(run)
        run.clear()

    for o in out:
        if run and (o["seg"] != run[-1]["seg"] or o["f"] - run[-1]["f"] > 1):
            flush()
        run.append(o)
    flush()
    for o in cleaned:
        o["x"], o["y"] = round(float(o["x"]), 2), round(float(o["y"]), 2)
        o["conf"] = round(float(o["conf"]), 3)
    return cleaned
