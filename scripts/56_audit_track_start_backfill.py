"""Offline conservative first-point backfill audit. Never modifies tracking or events."""
import argparse
import json
import math
from pathlib import Path
from collections import Counter
import numpy as np


def propose(report):
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    raw={int(r["frame"]):r["candidates"] for r in report["per_frame"]}
    track={int(r["f"]):r for r in run["ball"]}
    scale=max(meta["width"],meta["height"])/1280.
    cfg=report["tracker_config"]
    spans=meta["analysis_spans"]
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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--labels",required=True,type=Path)
    p.add_argument("--zones",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    report=json.loads(a.report.read_text());labels=json.loads(a.labels.read_text());zones=json.loads(a.zones.read_text())
    meta=report["pipeline"]["unfiltered"]["meta"];video=Path(report["video"]).expanduser().resolve()
    if (Path(labels["video"]).resolve()!=video or labels["video_bytes"]!=video.stat().st_size
        or [labels["width"],labels["height"]]!=[meta["width"],meta["height"]]
        or any(zones.get(k)!=labels[k] for k in ("video","video_bytes","width","height","frames"))
        or zones["center_labels"]!=sorted(labels["labels"],key=lambda r:r["frame"])):
        raise SystemExit("Review identity mismatch")
    marks={int(r["frame"]):r for r in labels["labels"]}
    zmap={int(r["frame"]):r["zone"] for r in zones["zones"]}
    if set(marks)!=set(zmap):raise SystemExit("Incomplete zone review")
    track={int(r["f"]):r for r in report["pipeline"]["unfiltered"]["ball"]}
    radius=6*max(meta["width"],meta["height"])/1280.
    rows=propose(report);added={r["frame"]:r for r in rows}
    counts=Counter()
    for r in rows:
        f=r["frame"];m=marks.get(f);r["zone"]=zmap.get(f)
        if m is None:status="unlabeled"
        elif m["kind"]=="invisible":status="invisible_sample"
        elif m["kind"]!="visible":status="uncertain"
        else:
            r["manual_error_px"]=round(math.dist(r["xy"],m["image_xy"]),3)
            status="correct" if math.dist(r["xy"],m["image_xy"])<=radius else "wrong"
        r["sample_status"]=status;counts[status]+=1
        print("Frame",f,"| conf:",round(r["confidence"],3),"| residual:",r["residual_px"],
              "|",status,"| zone:",r["zone"],"| manual err:",r.get("manual_error_px"))
    metrics={}
    for name,allowed in (("near",{"near_half"}),("priority",{"near_half","far_kitchen"}),("all_visible",None)):
        eligible=[f for f,m in marks.items() if m["kind"]=="visible" and (allowed is None or zmap[f] in allowed)]
        baseline=sum(f in track and math.dist([track[f]["x"],track[f]["y"]],marks[f]["image_xy"])<=radius for f in eligible)
        gain=sum(f in added and added[f]["sample_status"]=="correct" for f in eligible)
        wrong=sum(f in added and added[f]["sample_status"]=="wrong" for f in eligible)
        metrics[name]=dict(visible=len(eligible),baseline_correct=baseline,proposed_correct=baseline+gain,new_wrong=wrong)
        print(name,metrics[name])
    out=dict(rows=rows,counts=dict(counts),metrics=metrics,
             note="Offline proposals only. Unlabeled additions require manual review; invisible does not prove false detection. No changes to tracker, bounce or IN/OUT.")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
    print("Proposal summary:",dict(counts));print(out["note"]);print("Saved:",a.output)

if __name__=="__main__":main()
