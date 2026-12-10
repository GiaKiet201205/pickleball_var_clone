"""Offline bounce audit: gap-supported measured turns and weak isolated exits.
No pose inference, no changes to V8.1, no automatic ground confirmation.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from importlib import import_module
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
evaluate=import_module("32_compare_short_bounces").evaluate


def gap_turns(track,spans,scale):
    out=[]
    for span in spans:
        lo,hi=int(span["start"]),int(span["end"])
        for f in range(lo+4,hi-2):
            center=track.get(f)
            if not center or center.get("state")!="det" or center.get("conf",0)<.25:continue
            seg=center.get("seg")
            def same(k,min_conf):
                p=track.get(k)
                return p is not None and p.get("seg")==seg and p.get("state")=="det" and p.get("conf",0)>=min_conf
            if not all(same(k,.15) for k in range(f+1,f+4)):continue
            for gap in (2,3):
                if not all(same(k,.07) for k in (f-gap-1,f-gap)):continue
                # Missing samples must not conceal another measured turn or a segment break.
                if any(track.get(k,{}).get("state")=="det" or
                       (k in track and track[k].get("seg")!=seg)
                       for k in range(f-gap+1,f)):continue
                fs=[f-gap-1,f-gap,f,f+1,f+2,f+3]
                pts=[track[k] for k in fs]
                z=np.array([[p["x"],p["y"]] for p in pts],float)
                if not np.isfinite(z).all():continue
                v=np.diff(z,axis=0)/np.diff(fs)[:,None]
                if np.max(np.linalg.norm(v,axis=1))>45*scale:continue
                if min(v[0,1],v[1,1])<2*scale or max(v[2:,1])>-.8*scale:continue
                if not .20<=-v[2,1]/v[1,1]<=1.5:continue
                if abs(v[0,1]-v[1,1])>max(3*scale,.45*v[1,1]):continue
                if abs(v[0,0]-v[1,0])>max(3*scale,.40*abs(v[1,0])):continue
                if np.max(np.abs(v[2:,0]-v[1,0]))>max(4*scale,.60*abs(v[1,0])):continue
                if np.max(np.abs(v[3:,1]-v[2,1]))>max(3*scale,.60*abs(v[2,1])):continue
                if any(p.get("t") is None for p in pts):continue
                dt=np.diff([float(p["t"]) for p in pts])/np.diff(fs)
                if not np.isfinite(dt).all() or min(dt)<=0 or max(dt)>2.5*min(dt):continue
                out.append(dict(frame=f,image_xy=z[2].tolist(),source="gap_supported_track_turn",
                                evidence_frames=fs,missing_interval=gap-1,confidence=[p["conf"] for p in pts],
                                velocity_px_frame=np.round(v,3).tolist(),review_only=True))
                break
    return out


def weak_exit(event,track,scale):
    if event.get("source")!="curved_side_floor":return None
    f=int(event["frame"])
    pts=[track.get(k) for k in range(f-3,f+2)]
    if any(p is None or p.get("state")!="det" for p in pts):return None
    if len({p.get("seg") for p in pts})!=1:return None
    if min(p.get("conf",0) for p in pts[:-1])<.15 or pts[-1].get("conf",1)>=.10:return None
    z=np.array([[p["x"],p["y"]] for p in pts],float)
    if event.get("image_xy") is None or math.dist(z[-2],event["image_xy"])>8*scale:return None
    v=np.diff(z,axis=0)
    if min(v[:3,1])<1.5*scale or v[3,1]>-2*scale:return None
    if np.linalg.norm(v[3])<1.8*np.linalg.norm(np.mean(v[:3],axis=0)):return None
    seg=pts[-1].get("seg")
    if any(track.get(k,{}).get("state")=="det" and track[k].get("seg")==seg for k in range(f+2,f+5)):return None
    return dict(frame=f,source=event["source"],exit_conf=pts[-1]["conf"],
                velocity_px_frame=np.round(v,3).tolist(),reason="isolated_weak_abrupt_exit",review_only=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--review",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text());m=json.loads(a.review.read_text());run=r["pipeline"]["unfiltered"];meta=run["meta"]
    video=Path(r["video"]).expanduser().resolve()
    if not m.get("review_complete") or Path(m["video"]).resolve()!=video or m["video_bytes"]!=video.stat().st_size or (m["width"],m["height"])!=(meta["width"],meta["height"]):
        raise SystemExit("Review/source mismatch")
    lo,hi=m["review_start"],m["review_end"]
    if lo<meta.get("first_frame",0) or hi>=meta.get("first_frame",0)+meta["n_frames_processed"]:raise SystemExit("Review outside report")
    scale=max(meta["width"],meta["height"])/1280.
    track={int(p["f"]):p for p in run["ball"]}
    spans=[dict(start=max(lo,s["start"]),end=min(hi,s["end"])) for s in meta["analysis_spans"] if s["start"]<=hi and s["end"]>=lo]
    base=[e for e in run["bounce_v81"]["retained"] if lo<=e["frame"]<=hi]
    marks=[e for e in m["events"] if e["kind"]=="bounce"]
    uncertain=[e["frame"] for e in m["events"] if e["kind"]=="uncertain"]
    def close(a,b):
        return abs(a["frame"]-b["frame"])<=3 and a.get("image_xy") is not None and b.get("image_xy") is not None and math.dist(a["image_xy"],b["image_xy"])<=15*scale
    new=[e for e in gap_turns(track,spans,scale) if not any(close(e,b) for b in base)]
    flags=[q for e in base if (q:=weak_exit(e,track,scale)) is not None]
    deferred={q["frame"] for q in flags}
    combined=sorted([e for e in base if e["frame"] not in deferred]+new,key=lambda e:e["frame"])
    def score(events):
        match,fp,ign=evaluate(events,marks,uncertain,3,15*scale)
        return dict(TP=len(match),FP=fp,FN=len(marks)-len(match),ignored=ign,
                    missed=[e["frame"] for i,e in enumerate(marks) if i not in match])
    for e in new:print("Gap turn:",e,flush=True)
    for e in flags:print("Weak exit flag:",e,flush=True)
    out=dict(baseline=score(base),add_only=score(base+new),experimental=score(combined),
             additions=new,weak_exit_flags=flags,review_only=True,
             note="Candidate-only experiment. Flags defer rather than disprove impacts; gaps use measured endpoints only. Pose and independent video review still required.")
    for k in ("baseline","add_only","experimental"):print(k,out[k])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,indent=2))
    print(out["note"]);print("Saved:",a.output)

if __name__=="__main__":main()
