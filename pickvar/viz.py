"""Vẽ overlay kết quả lên frame (dùng cho video xuất ra & giao diện trọng tài)."""
from __future__ import annotations
import bisect

import cv2

from .court import CourtHomography, draw_court_on_image

SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
STATE_COLOR = {"det": (0, 255, 255), "interp": (255, 160, 0), "pred": (160, 160, 160)}


def draw_ball_trail(img, points):
    """Thin fading measured history, leaving the latest real ball unobscured."""
    valid=[]
    for point in reversed(points):
        if point.get('state')!='det' and not (point.get('display_only') and point.get('state')=='interp'):break
        if valid and (valid[-1]['f']-point['f']!=1 or valid[-1]['seg']!=point['seg']):break
        valid.append(point)
    valid.reverse()
    for i in range(1,len(valid)-1):
        a,b=valid[i-1],valid[i]
        x1,y1=round(a['x']),round(a['y']);x2,y2=round(b['x']),round(b['y'])
        left,top=max(0,min(x1,x2)-2),max(0,min(y1,y2)-2)
        right,bottom=min(img.shape[1],max(x1,x2)+3),min(img.shape[0],max(y1,y2)+3)
        if right<=left or bottom<=top:continue
        roi=img[top:bottom,left:right];layer=roi.copy()
        color=(220,80,230) if b.get('display_only') else (194,227,66)
        cv2.line(layer,(x1-left,y1-top),(x2-left,y2-top),color,1,cv2.LINE_AA)
        alpha=.08+.6*i/len(valid)
        cv2.addWeighted(layer,alpha,roi,1-alpha,0,dst=roi)


class Overlay:
    def __init__(self, result: dict, H: CourtHomography | None = None, trail=None, event_hold=45):
        if trail is None:trail=max(2,round(result.get('meta',{}).get('fps',30)*.28))
        self.res, self.H, self.trail, self.hold = result, H, trail, event_hold
        replay = result.get('display_ball',result['ball']) if result.get('meta',{}).get('ball_tracking_backend')=='v2' else result['ball']
        self.ball = {b["f"]: b for b in replay}
        self.players = {int(k): v for k, v in result["players"].items()}
        self.pkeys = sorted(self.players)
        self.events = result["events"]

    def draw(self, frame, f: int):
        img = frame.copy()
        if self.H is not None:
            draw_court_on_image(img, self.H, (0, 255, 255), 2)
        # người chơi
        i = bisect.bisect_left(self.pkeys, f)
        near = [self.pkeys[j] for j in (i - 1, i) if 0 <= j < len(self.pkeys)]
        if near:
            k = min(near, key=lambda a: abs(a - f))
            if abs(k - f) <= 3:
                for p in self.players[k]:
                    x1, y1, x2, y2 = map(int, p["bbox"])
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 200, 0), 2)
                    cv2.putText(img, f"P{p['id']}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
                    for a, b in SKELETON:
                        if p["kpts"][a][2] > .3 and p["kpts"][b][2] > .3:
                            cv2.line(img, tuple(map(int, p["kpts"][a][:2])), tuple(map(int, p["kpts"][b][:2])), (0, 200, 255), 2)
                    for idx in (15, 16):
                        if p["kpts"][idx][2] > .3:
                            cv2.circle(img, tuple(map(int, p["kpts"][idx][:2])), 6, (0, 0, 255), -1)
        # đường bay
        if f in self.ball:
            draw_ball_trail(img,[self.ball[g] for g in range(f-self.trail,f+1) if g in self.ball])
        # sự kiện
        y = 30
        for ev in self.events:
            if 0 <= f - ev["frame"] <= self.hold:
                if ev["type"] == "bounce":
                    if ev.get('ground_contact')!='confirmed':continue
                    v = ev.get("verdict", "?")
                    col = (0, 200, 0) if v == "IN" else (0, 0, 255) if v == "OUT" else (200, 200, 200)
                    txt = f"BOUNCE {v}" + (" (close)" if ev.get("close_call") else "")
                elif ev["type"] == "hit":
                    owner = ev.get('player_id')
                    txt, col = (f"HIT P{owner}" if owner is not None else "HIT"), (255, 200, 0)
                else:
                    txt, col = f"KITCHEN? P{ev['player_id']}", (0, 140, 255)
                cv2.putText(img, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
                y += 34
        cv2.putText(img, f"frame {f}", (20, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return img
