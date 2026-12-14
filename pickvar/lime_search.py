"""Propose a small YOLO crop from compact moving green/yellow highlights."""
import cv2
import numpy as np


class LimeSearch:
    def __init__(self):
        self.previous = None
        self.points = []
        self.last = None

    def update(self, frame, f, scene, people=()):
        h,w = frame.shape[:2]
        scale = w/1280
        green = cv2.extractChannel(frame,1)
        old = self.previous
        self.previous = green
        continuous = self.last == (f-1,scene) and old is not None and old.shape == green.shape
        self.last = (f,scene)
        previous, self.points = self.points, []
        if not continuous:
            return None
        # Use the green channel to keep tiny yellow balls after chroma subsampling.
        blue = cv2.extractChannel(frame,0)
        red = cv2.extractChannel(frame,2)
        mask = (green>155) & (cv2.subtract(green,blue)>17) & (cv2.subtract(green,red)>7)
        motion = cv2.subtract(green,old)
        _,_,stats,centers = cv2.connectedComponentsWithStats(mask.astype('uint8'))
        matches = []
        for (x,y,a,b,n),center in zip(stats[1:],centers[1:]):
            if not (3*scale**2 <= n <= 180*scale**2 and max(a,b)<=22*scale and max(a,b)<=3*min(a,b)):
                continue
            if not (.04*w<center[0]<.96*w and .07*h<center[1]<.96*h):
                continue
            if np.count_nonzero((motion[y:y+b,x:x+a]>24)&mask[y:y+b,x:x+a]) < .2*n:
                continue
            # Reject patches belonging to a larger bright shirt or shoe.
            cx,cy = np.rint(center).astype(int)
            radius = max(6,round(12*scale))
            patch = green[cy-radius:cy+radius+1,cx-radius:cx+radius+1]
            if patch.shape != (2*radius+1,2*radius+1):
                continue
            border = np.concatenate((patch[0],patch[-1],patch[1:-1,0],patch[1:-1,-1]))
            peak = int(green[y:y+b,x:x+a].max())
            if peak < 180 or np.count_nonzero(border>peak-33) > len(border)*.15:
                continue
            # Do not spend this extra pass on fluorescent shoes. The normal
            # detector and tracker still see the entire player and floor.
            if any(left-5*scale <= cx <= right+5*scale and
                   bottom-.18*(bottom-top) <= cy <= bottom+6*scale
                   for left,top,right,bottom in (p['bbox'] for p in people)):
                continue
            self.points.append(center)
            if any(3*scale <= np.linalg.norm(center-p) <= 70*scale for p in previous):
                color = int(green[cy,cx])-int(blue[cy,cx])
                matches.append((color+peak-int(border.mean()),center))
        matches.sort(key=lambda item: item[0],reverse=True)
        if not matches or (len(matches)>1 and matches[0][0]-matches[1][0]<25):
            return None
        return matches[0][1]
