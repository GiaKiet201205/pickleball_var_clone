"""Conservative offline track-start recovery, shared with the validated audit."""
import math
import numpy as np


def propose_backfill(ball,raw,spans,cfg,width,height):
    track={int(r["f"]):r for r in ball}
    scale=max(width,height)/1280.
    seen=set();out=[]
    for f,t in sorted(track.items()):
        seg=t["seg"]
        if seg in seen:continue
        seen.add(seg)
        k=f-1
        if k in track or k not in raw:continue
        if not any(s["start"]<=k and f+2<=s["end"] for s in spans):continue
        follow=[track.get(f+i) for i in range(3)]
        if any(not q or q["state"]!="det" or q["seg"]!=seg for q in follow):continue
        pts=np.array([[q["x"],q["y"]] for q in follow],float)
        # Only use cached detections when the following measured points
        # agree with the raw report, not an independently differing pass.
        if any(not any(math.dist(c[:2],p)<=1.5*scale and abs(c[2]-q["conf"])<=.03
                       for c in raw.get(f+i,[])) for i,(p,q) in enumerate(zip(pts,follow))):continue
        v0=pts[1]-pts[0];v1=pts[2]-pts[1]
        speed=float(np.linalg.norm(v0))
        if not 2*scale<=speed<=cfg["gate_px"]*scale:continue
        if np.linalg.norm(v1-v0)>max(4*scale,.35*speed):continue
        options=[]
        for x,y,c in raw[k]:
            if c<max(.1,cfg["acquire_min_conf"]):continue
            v=pts[0]-[x,y];d=float(np.linalg.norm(v-v0))
            if not 1.5*scale<=np.linalg.norm(v)<=2*cfg["gate_px"]*scale:continue
            if d>max(4*scale,.35*speed) or np.dot(v,v0)<=0:continue
            options.append((d,x,y,c))
        if len(options)!=1:continue
        d,x,y,c=options[0]
        out.append(dict(frame=k,segment=seg,xy=[x,y],confidence=c,
                        residual_px=round(d,3),support_frames=[f,f+1,f+2],
                        review_only=True))
    return out

def apply_backfill(ball,proposals,timestamps):
    """Add actual measured candidates only; leave all V4 observations unchanged."""
    existing={int(p["f"]) for p in ball}
    added=[]
    for r in proposals:
        f=int(r["frame"])
        if f in existing or f not in timestamps:
            continue
        x,y=r["xy"]
        added.append(dict(f=f,x=round(float(x),2),y=round(float(y),2),
                          conf=round(float(r["confidence"]),3),state="det",
                          seg=r["segment"],t=timestamps[f],backfilled=True,
                          backfill_method="confirmed_start_v1"))
        existing.add(f)
    return sorted(list(ball)+added,key=lambda p:p["f"]),added
