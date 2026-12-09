"""Experimental measured three-frame turn proposals from cached YOLO detections.

No tracking interpolation, no training, no line calls. A 2D turn can also be a
racket strike or wrong association. Compare against independently reviewed
contacts; do not treat proposals as confirmed bounces.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path


def proposals(raw, spans, conf, min_vy, max_step):
    result=[]
    for span in spans:
        start,end=int(span["start"]),int(span["end"])
        # Only consecutive actual detections. Reject paths that could jump
        # between a stationary distractor and the moving ball.
        for f in range(start+1,end):
            left=[p for p in raw.get(f-1,[]) if p[2]>=conf]
            center=[p for p in raw.get(f,[]) if p[2]>=conf]
            right=[p for p in raw.get(f+1,[]) if p[2]>=conf]
            for b in center:
                best=None
                for a in left:
                    vx,vy=b[0]-a[0],b[1]-a[1]
                    if vy<min_vy or math.hypot(vx,vy)>max_step:continue
                    for c in right:
                        ux,uy=c[0]-b[0],c[1]-b[1]
                        if uy>-min_vy or math.hypot(ux,uy)>max_step:continue
                        if not .25<=-uy/vy<=2.5:continue
                        if abs(ux-vx)>max(3.,.65*(abs(vx)+abs(ux)+abs(vy)+abs(uy))):continue
                        score=(a[2]+b[2]+c[2])/3-.02*abs(ux-vx)
                        item=dict(frame=f,image_xy=b[:2],score=score,
                                  conf=[round(p[2],3) for p in (a,b,c)],
                                  vy=[round(vy,2),round(uy,2)])
                        if best is None or score>best["score"]:best=item
                if best is not None:result.append(best)
    # Suppress local duplicates, not unrelated simultaneous image objects.
    kept=[]
    for p in sorted(result,key=lambda p:p["score"],reverse=True):
        if not any(abs(p["frame"]-q["frame"])<=2 and
                   math.dist(p["image_xy"],q["image_xy"])<=max_step*.5 for q in kept):
            kept.append(p)
    return sorted(kept,key=lambda p:p["frame"])


def evaluate(events, marks, uncertain, tol, radius):
    # Small review: choose spatially compatible matches, prioritize minimum
    # frame offset; do not count duplicate events as additional true positives.
    pairs=[]
    for i,p in enumerate(events):
        for j,e in enumerate(marks):
            gap=abs(p["frame"]-e["frame"])
            if gap>tol:continue
            xy=e.get("image_xy");pred=p.get("image_xy")
            dist=math.dist(xy,pred) if xy is not None and pred is not None else None
            if xy is not None and (dist is None or dist>radius):continue
            pairs.append((gap,dist if dist is not None else 0.,i,j,dist))
    used=set();matched={}
    for _,_,i,j,dist in sorted(pairs):
        if i in used or j in matched:continue
        used.add(i);matched[j]=(events[i],dist)
    ignored=sum(i not in used and any(abs(p["frame"]-u)<=tol for u in uncertain)
                for i,p in enumerate(events))
    return matched,len(events)-len(used)-ignored,ignored


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--review",type=Path,required=True)
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    review=json.loads(a.review.read_text())
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    if not review.get("review_complete"):raise SystemExit("Review is not complete")
    if (Path(report["video"]).expanduser().resolve()!=Path(review["video"]).expanduser().resolve()
        or (int(meta["width"]),int(meta["height"]))!=(review["width"],review["height"])):
        raise SystemExit("Report and review source/dimensions mismatch")
    lo,hi=review["review_start"],review["review_end"]
    if lo<0 or hi>=len(report["per_frame"]):raise SystemExit("Review outside candidate cache")
    marks=[e for e in review["events"] if e["kind"]=="bounce"]
    uncertain=[e["frame"] for e in review["events"] if e["kind"]=="uncertain"]
    raw={int(p["frame"]):p["candidates"] for p in report["per_frame"]}
    spans=meta.get("analysis_spans") or [dict(start=lo,end=hi)]
    spans=[dict(start=max(lo,int(s["start"])),end=min(hi,int(s["end"]))) for s in spans
           if int(s["end"])>=lo and int(s["start"])<=hi]
    scale=max(meta["width"],meta["height"])/1280.
    radius=15*scale;tol=3
    baseline=[e for e in run["events"] if e["type"]=="bounce" and lo<=e["frame"]<=hi
              and e.get("ground_contact") in ("confirmed","estimated")]
    print(f"Reviewed frames {lo}-{hi}; true={len(marks)} uncertain={len(uncertain)}")
    print(f"Match tolerance +/-{tol} frames and {radius:.1f}px contact proximity (heuristic).")
    print("True contact frames:",[e["frame"] for e in marks])
    def show(name,events):
        m,fp,ignored=evaluate(events,marks,uncertain,tol,radius)
        print(f"\\n{name}: proposals={len(events)} matched={len(m)} unmatched={fp} ignored={ignored}")
        for j,e in enumerate(marks):
            if j not in m:print(f"  {e['frame']}: MISSED");continue
            q,d=m[j]
            print(f"  {e['frame']}: proposal={q['frame']} distance={round(d,1) if d is not None else None} conf={q.get('conf')} vy={q.get('vy')}")
    show("Saved confirmed/estimated candidates",baseline)
    for conf in (.10,.15,.20):
        events=proposals(raw,spans,conf,1.5*scale,45*scale)
        show(f"Raw measured 3-frame turns conf>={conf:.2f}",events)
    print("\\nExperimental proposals only: not proof of floor contact or correct ball identity.")
    print("No inference, video export, or production config changes.")


if __name__=="__main__":main()
