"""Phát hiện bóng chạm đất từ quỹ đạo và đối chiếu hình học sân."""
from __future__ import annotations
import bisect
import math

import numpy as np

from .court import CourtHomography, line_call



# ------------------------------------------------------------------ tiện ích
def _segments(ball):
    segs, cur = [], []
    for i, b in enumerate(ball):
        if cur and (b["f"] - ball[cur[-1]]["f"] > 1 or b["seg"] != ball[cur[-1]]["seg"]):
            segs.append(cur)
            cur = []
        cur.append(i)
    if cur:
        segs.append(cur)
    return segs


def _nms(cands, key, min_sep):
    kept = []
    for c in sorted(cands, key=key, reverse=True):
        if all(abs(c["frame_exact"] - k["frame_exact"]) >= min_sep for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda c: c["frame_exact"])


def _angle_deg(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / (na * nb), -1, 1))))


def _time_axis(points,fps):
    """Physical time in nominal frame units, retaining sample indices separately."""
    frames=np.array([p['f'] for p in points],float)
    known=[p for p in points if p.get('t') is not None]
    if len(known)>=2 and all(b['t']>a['t'] for a,b in zip(known,known[1:])):
        times=np.interp(frames,[p['f'] for p in known],[p['t'] for p in known])
        return (times-times[0])*fps,float(times[0])
    return frames-frames[0],float(frames[0]/fps)


# ------------------------------------------------------------------ bóng chạm đất
def detect_bounces_vertical(ball, fps, win=3, min_vy=1.5, ratio_range=(0.2, 1.4), min_det_frac=0.6):
    """Camera GÓC THƯỜNG: bóng chạm đất = y(ảnh) đạt cực đại (thấp nhất) rồi đổi chiều đi lên.
    Thời điểm chính xác (dưới mức frame) = giao điểm 2 đường thẳng fit trước & sau điểm nảy."""
    cands = []
    for seg in _segments(ball):
        if len(seg) < 2 * win + 1:
            continue
        f = np.array([ball[i]["f"] for i in seg], float)
        clock,origin=_time_axis([ball[i] for i in seg],fps)
        x = np.array([ball[i]["x"] for i in seg], float)
        y = np.array([ball[i]["y"] for i in seg], float)
        isdet = np.array([ball[i]["state"] == "det" for i in seg])
        for i in range(win, len(seg) - win):
            if y[i] < y[i - win:i + win + 1].max():
                continue
            if isdet[i - win:i + win + 1].mean() < min_det_frac:
                continue
            a1, b1 = np.polyfit(clock[i - win:i], y[i - win:i], 1)
            a2, b2 = np.polyfit(clock[i + 1:i + 1 + win], y[i + 1:i + 1 + win], 1)
            if a1 < min_vy or a2 > -0.3 * min_vy:
                continue
            ratio = -a2 / a1
            if not (ratio_range[0] <= ratio <= ratio_range[1]):
                continue
            ts = (b2 - b1) / (a1 - a2)
            if not (clock[i - 1] <= ts <= clock[i + 1]):
                ts = clock[i]
            sample=float(np.interp(ts,clock,f))
            cands.append({
                "type": "bounce", "source": "side_vertical",
                "frame": int(round(sample)), "frame_exact": sample, "t": origin+float(ts/fps),
                "image_xy": [float(np.interp(ts, clock, x)), float(a1 * ts + b1)],
                "confidence": "high" if isdet[i - win:i + win + 1].all() else "medium",
                "features": {"vy_in": round(float(a1), 2), "vy_out": round(float(a2), 2), "ratio": round(float(ratio), 2)},
                "_score": float(a1),
            })
    return _nms(cands, key=lambda c: c["_score"], min_sep=2 * win)


def detect_bounces_speed_drop(ball, fps, win=3, ratio_range=(0.45, 0.9), max_angle=25, min_speed=3.0):
    """Camera TRÊN CAO: không thấy độ cao nên chỉ dùng dấu hiệu bóng nảy làm mất tốc độ ngang
    mà hầu như không đổi hướng. Độ tin cậy THẤP - nên ghép với camera góc thường."""
    cands = []
    for seg in _segments(ball):
        if len(seg) < 2 * win + 1:
            continue
        f = np.array([ball[i]["f"] for i in seg], float)
        clock,origin=_time_axis([ball[i] for i in seg],fps)
        p = np.array([[ball[i]["x"], ball[i]["y"]] for i in seg], float)
        for i in range(win, len(seg) - win):
            before,after=clock[i]-clock[i-win],clock[i+win]-clock[i]
            if min(before,after)<=0:continue
            v_in,v_out=(p[i]-p[i-win])/before,(p[i+win]-p[i])/after
            s_in, s_out = np.linalg.norm(v_in), np.linalg.norm(v_out)
            if s_in < min_speed:
                continue
            r = s_out / s_in
            if ratio_range[0] <= r <= ratio_range[1] and _angle_deg(v_in, v_out) <= max_angle:
                cands.append({
                    "type": "bounce", "source": "top_speed_drop",
                    "frame": int(f[i]), "frame_exact": float(f[i]), "t": origin+float(clock[i]/fps),
                    "image_xy": [float(p[i][0]), float(p[i][1])], "confidence": "low",
                    "features": {"speed_ratio": round(float(r), 2)}, "_score": 1 - r,
                })
    return _nms(cands, key=lambda c: c["_score"], min_sep=2 * win)


def detect_side_ground_impulses(ball,fps,win=3,min_vy=1.5):
    """A perspective bounce can reduce image-y velocity without reversing it."""
    candidates=[]
    for segment in _segments(ball):
        points=[ball[k] for k in segment]
        if len(points)<2*win+1:continue
        clock,origin=_time_axis(points,fps)
        xy=np.array([[p['x'],p['y']] for p in points])
        for i in range(win,len(points)-win):
            left,right=clock[i]-clock[i-win],clock[i+win]-clock[i]
            if min(left,right)<=0:continue
            vin=(xy[i]-xy[i-win])/left;vout=(xy[i+win]-xy[i])/right
            speed=np.linalg.norm(vin);drop=vin[1]-vout[1]
            if (vin[1]<min_vy or vout[1]>=vin[1]*.8 or drop<max(2.,speed*.2) or
                _angle_deg(vin,vout)>60 or abs(vout[0]-vin[0])>max(2.,speed*.5)):continue
            if vin[0]*vout[0]<0 and min(abs(vin[0]),abs(vout[0]))>speed*.15:continue
            candidates.append(dict(type='bounce',source='side_ground_impulse',frame=points[i]['f'],
                                   frame_exact=float(points[i]['f']),t=origin+clock[i]/fps,
                                   image_xy=xy[i].tolist(),confidence='low',
                                   features=dict(vy_in=float(vin[1]),vy_out=float(vout[1])),_score=float(drop/max(speed,1.))))
    return _nms(candidates,key=lambda e:e['_score'],min_sep=2*win)


def _person_in_reach(point,players,keys,frame,fps):
    """Any person whose body or hand could have touched the ball at this point."""
    for key in keys[bisect.bisect_left(keys,frame-2):bisect.bisect_right(keys,frame+2)]:
        for person in players[key]:
            if not person.get('bbox'):continue
            a,b,c,d=person['bbox'];w,h=max(c-a,1.),max(d-b,1.)
            if a-.25*w<=point[0]<=c+.25*w and b-.15*h<=point[1]<=d+.10*h:return True
            for index in (9,10):
                kpts=person.get('kpts',[])
                if len(kpts)>index and kpts[index][2]>=.3 and np.hypot(point[0]-kpts[index][0],point[1]-kpts[index][1])<=max(30.,.25*max(w,h)):
                    return True
    return False


def detect_side_isolated_floor_turns(ball,players,fps,win=3,min_vy=1.5):
    """Side view: image-y speed collapses while nobody is within reach.

    The lateral component may change a lot (spin, angled bounce, perspective), so the
    strict lateral limit of detect_side_ground_impulses does not apply. Without a
    person in reach the turn cannot be a paddle strike.
    """
    keys=sorted(players);candidates=[]
    for segment in _segments(ball):
        points=[ball[k] for k in segment]
        if len(points)<2*win+1:continue
        clock,origin=_time_axis(points,fps)
        xy=np.array([[p['x'],p['y']] for p in points])
        for i in range(win,len(points)-win):
            if sum(p['state']=='det' for p in points[i-win:i+win+1])<.6*(2*win+1):continue
            left,right=clock[i]-clock[i-win],clock[i+win]-clock[i]
            if min(left,right)<=0:continue
            vin=(xy[i]-xy[i-win])/left;vout=(xy[i+win]-xy[i])/right
            speed=np.linalg.norm(vin);drop=vin[1]-vout[1]
            if vin[1]<min_vy or speed<3. or vout[1]>vin[1]*.5 or drop<max(2.,speed*.3):continue
            if keys and _person_in_reach(xy[i],players,keys,points[i]['f'],fps):continue
            candidates.append(dict(type='bounce',source='side_isolated_floor',frame=points[i]['f'],
                                   frame_exact=float(points[i]['f']),t=origin+clock[i]/fps,
                                   image_xy=xy[i].tolist(),confidence='low',
                                   features=dict(vy_in=float(vin[1]),vy_out=float(vout[1])),_score=float(drop/max(speed,1.))))
    return _nms(candidates,key=lambda e:e['_score'],min_sep=2*win)


def compute_events(ball, players, H: CourtHomography | None, fps, view, cfg) -> list[dict]:
    e, c = cfg["analyze"]["events"], cfg["analyze"]["court"]
    if view == "side":
        bounces = detect_bounces_vertical(ball, fps, e["bounce_win"], e["bounce_min_vy"], tuple(e["bounce_ratio"]))
        # In a baseline perspective the ball can keep moving down the image
        # after a bounce while its vertical speed drops sharply. It need not
        # reverse its image-y direction. Ground verification still fits both
        # measured legs and rejects racket turns and smooth airborne arcs.
        forward=detect_side_ground_impulses(ball,fps,e['bounce_win'],e['bounce_min_vy'])
        isolated=detect_side_isolated_floor_turns(ball,players or {},fps,e['bounce_win'],e['bounce_min_vy'])
        bounces=_nms(bounces+forward+isolated,key=lambda c:c['_score'],min_sep=2*e['bounce_win'])
    else:
        bounces = detect_bounces_speed_drop(ball, fps, e["bounce_win"], tuple(e["speed_drop_ratio"]), e["speed_drop_max_angle"])
    for b in bounces:
        b.pop("_score", None)
        if H is not None:
            fit_error = H.meta.get('rms_cm')
            try:
                fit_ok = fit_error is not None and (math.isfinite(float(fit_error)) and 0 <= float(fit_error) <= c.get('max_calibration_rms_cm', 4.))
            except (ValueError, TypeError):
                fit_ok = False
            if fit_ok:
                b.update(line_call(H.image_to_court([b["image_xy"]])[0], c["contact_radius_m"], c["close_band_m"]))
            else:
                b.update(needs_review=True, line_call_reason='calibration_fit_error')
    events = sorted(bounces, key=lambda x: x["frame_exact"])
    for ev in events:
        ev["frame_exact"] = round(ev["frame_exact"], 2)
        ev["t"] = round(ev["t"], 3)
        ev["image_xy"] = [round(v, 1) for v in ev["image_xy"]] if "image_xy" in ev else None
    return events


# ------------------------------------------------------------------ ghép 2 camera
def ball_position_at(ball, frame_exact, max_gap=3):
    if not ball:
        return None
    fa = np.array([b["f"] for b in ball], float)
    i = int(np.searchsorted(fa, frame_exact))
    lo, hi = max(0, i - 1), min(len(ball) - 1, i)
    if abs(fa[lo] - frame_exact) > max_gap and abs(fa[hi] - frame_exact) > max_gap:
        return None
    if lo == hi or fa[hi] == fa[lo]:
        return [ball[lo]["x"], ball[lo]["y"]]
    if fa[hi] - fa[lo] > 2 * max_gap:
        j = lo if abs(fa[lo] - frame_exact) < abs(fa[hi] - frame_exact) else hi
        return [ball[j]["x"], ball[j]["y"]]
    a = (frame_exact - fa[lo]) / (fa[hi] - fa[lo])
    return [ball[lo]["x"] * (1 - a) + ball[hi]["x"] * a, ball[lo]["y"] * (1 - a) + ball[hi]["y"] * a]


def fuse_cams(side: dict, top: dict, H_side, H_top, offset_s: float, cfg) -> list[dict]:
    """Thời điểm nảy lấy từ camera side (độ chính xác cao) -> tra vị trí bóng ở camera top cùng thời điểm
    -> chiếu xuống sân bằng Homography của top. t_top = t_side + offset_s."""
    c, fz = cfg["analyze"]["court"], cfg["analyze"]["fusion"]
    fps_top = top["meta"]["fps"]
    out, used_top = [], set()
    top_b = [e for e in top["events"] if e["type"] == "bounce" and e.get('ground_contact')=='confirmed']

    def judge(H, ball, f_exact):
        p = ball_position_at(ball, f_exact)
        if p is None or H is None:
            return None
        lc = line_call(H.image_to_court([p])[0], c["contact_radius_m"], c["close_band_m"])
        lc["image_xy"] = [round(float(p[0]), 1), round(float(p[1]), 1)]
        return lc

    for e in [e for e in side["events"] if e["type"] == "bounce" and e.get('ground_contact')=='confirmed']:
        t = e["t"]
        res_side = {k: e[k] for k in ("court_xy", "verdict", "signed_dist_m", "close_call", "image_xy") if k in e}
        res_top = judge(H_top, top["ball"], (t + offset_s) * fps_top)
        for j, tb in enumerate(top_b):
            if abs(tb["t"] - (t + offset_s)) <= fz["match_tol_s"]:
                used_top.add(j)
        final = res_top if (fz["prefer"] == "top" and res_top) else (res_side or res_top)
        item = {"t": t, "source": "side+top" if res_top else "side", "side": res_side or None, "top": res_top,
                "final": final, "confidence": e["confidence"]}
        if res_side and res_top and "court_xy" in res_side and "verdict" in res_side:
            d = float(np.hypot(res_side["court_xy"][0] - res_top["court_xy"][0], res_side["court_xy"][1] - res_top["court_xy"][1]))
            item["disagreement_m"] = round(d, 3)
            item["cameras_agree"] = d <= fz["agree_tol_m"] and res_side["verdict"] == res_top["verdict"]
            if not item["cameras_agree"]:
                item["needs_review"] = True
        else:
            item.update(cameras_agree=False, needs_review=True)
        out.append(item)
    for j, tb in enumerate(top_b):
        if j not in used_top:
            out.append({"t": tb["t"] - offset_s, "source": "top_only", "side": None,
                        "top": {k: tb[k] for k in ("court_xy", "verdict", "signed_dist_m", "close_call", "image_xy") if k in tb},
                        "final": {k: tb[k] for k in ("court_xy", "verdict", "signed_dist_m", "close_call") if k in tb},
                        "confidence": "low", "needs_review": True})
    if c.get("strict_var", False):
        from .adjudication import strict_candidate
        out = [strict_candidate(item) for item in out]
    return sorted(out, key=lambda x: x["t"])


def timestamp_stream_events(events,ball,frame_times,fps,accel_ratio=1.6,min_angle=30):
    """Use source timestamps; report only ground-contact candidates."""
    keys=sorted(frame_times)
    if not keys:return [e for e in events if e['type']=='bounce']
    pts=[frame_times[k] for k in keys]
    return [dict(e,t=float(np.interp(e['frame_exact'],keys,pts))) for e in events if e['type']=='bounce']
