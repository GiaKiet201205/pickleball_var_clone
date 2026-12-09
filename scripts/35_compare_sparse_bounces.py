"""Experimental sparse measured bounce proposals (review only).

Use two consecutive incoming measurements, a gap, a measured turn point,
and an immediately following outgoing measurement. Never fill the gap or
claim verified ground contact. Evaluate only the completed manual interval.
"""
import argparse
import json
import math
from pathlib import Path
from importlib import import_module

short=import_module("32_compare_short_bounces")


def sparse_proposals(raw,spans,max_gap,scale,conf=.15):
    found=[]
    for span in spans:
        lo,hi=span["start"],span["end"]
        def points(f):
            return [p for p in raw.get(f,[]) if p[2]>=conf]
        for f in range(lo+3,hi):
            for b in points(f):
                best=None
                for c in points(f+1):
                    ux,uy=c[0]-b[0],c[1]-b[1]
                    if not -45*scale<=uy<=-1.5*scale or math.hypot(ux,uy)>45*scale:continue
                    for gap in range(2,min(max_gap,f-lo-1)+1):
                        for a in points(f-gap):
                            vx,vy=(b[0]-a[0])/gap,(b[1]-a[1])/gap
                            if vy<1.5*scale or math.hypot(vx,vy)>45*scale:continue
                            if not .25<=-uy/vy<=2.5:continue
                            if abs(ux-vx)>max(3*scale,.65*(abs(vx)+abs(ux)+abs(vy)+abs(uy))):continue
                            for prev in points(f-gap-1):
                                wx,wy=a[0]-prev[0],a[1]-prev[1]
                                if wy<1.*scale or math.hypot(wx,wy)>45*scale:continue
                                # Broad acceleration allowance, but require a
                                # coherent incoming direction, not a static
                                # proposal joined to a distant moving object.
                                if abs(wx-vx)>max(3*scale,abs(vx)*.65+gap*.2*scale):continue
                                if abs(wy-vy)>max(2.5*scale,abs(vy)*.65+gap*.2*scale):continue
                                score=sum(p[2] for p in (prev,a,b,c))/4-.008*gap-.015*abs(ux-vx)
                                item=dict(frame=f,image_xy=b[:2],score=score,
                                          source="sparse_measured_turn",
                                          evidence_frames=[f-gap-1,f-gap,f,f+1],
                                          missing_interval=gap-1,
                                          vy=[round(wy,2),round(vy,2),round(uy,2)])
                                if best is None or score>best["score"]:best=item
                if best is not None:found.append(best)
    return merge([],found,scale)


def merge(base,extra,scale):
    kept=list(base)
    for e in sorted(extra,key=lambda p:p.get("score",0),reverse=True):
        if any(abs(e["frame"]-q["frame"])<=3 and
               e.get("image_xy") is not None and q.get("image_xy") is not None and
               math.dist(e["image_xy"],q["image_xy"])<=15*scale for q in kept):
            continue
        kept.append(e)
    return sorted(kept,key=lambda p:p["frame"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--review",type=Path,required=True)
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    review=json.loads(a.review.read_text())
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    if not review.get("review_complete"):raise SystemExit("Complete manual review first")
    if (Path(report["video"]).expanduser().resolve()!=Path(review["video"]).expanduser().resolve()
        or (int(meta["width"]),int(meta["height"]))!=(review["width"],review["height"])):
        raise SystemExit("Report/review source or dimensions differ")
    lo,hi=review["review_start"],review["review_end"]
    raw={int(p["frame"]):p["candidates"] for p in report["per_frame"]}
    if not all(f in raw for f in range(lo,hi+1)):raise SystemExit("Review outside cached detections")
    spans=meta.get("analysis_spans") or [dict(start=lo,end=hi)]
    spans=[dict(start=max(lo,int(s["start"])),end=min(hi,int(s["end"]))) for s in spans
           if int(s["end"])>=lo and int(s["start"])<=hi]
    marks=[e for e in review["events"] if e["kind"]=="bounce"]
    uncertain=[e["frame"] for e in review["events"] if e["kind"]=="uncertain"]
    scale=max(meta["width"],meta["height"])/1280.
    base=[e for e in run["events"] if e["type"]=="bounce" and lo<=e["frame"]<=hi
          and e.get("ground_contact") in ("confirmed","estimated")]
    turns=short.proposals(raw,spans,.15,1.5*scale,45*scale)
    combined=merge(base,turns,scale)
    print(f"Review {lo}-{hi} | true={len(marks)} | uncertain={len(uncertain)}")
    print("Matching: +/-3 frames and 15px at 1280px scale; proposals only, not ground confirmation.")
    def show(name,events):
        matched,fp,ignored=short.evaluate(events,marks,uncertain,3,15*scale)
        tp=len(matched);fn=len(marks)-tp
        print(f"\n{name}: total={len(events)} TP={tp} FP={fp} FN={fn} ignored={ignored}")
        print("Matched:",[(marks[j]["frame"],e["frame"],round(d,1) if d is not None else None)
                           for j,(e,d) in sorted(matched.items())])
        print("Missed:",[e["frame"] for j,e in enumerate(marks) if j not in matched])
        used={id(e) for e,d in matched.values()}
        print("Unmatched:",[(e["frame"],e.get("source"),e.get("image_xy")) for e in events
                            if id(e) not in used and not any(abs(e["frame"]-u)<=3 for u in uncertain)])
    show("Saved baseline",base)
    show("Baseline + measured 3-frame turns",combined)
    for gap in (4,6,8):
        extra=sparse_proposals(raw,spans,gap,scale)
        show(f"Sparse only max measurement separation={gap}",extra)
        print("Sparse evidence:",[(e["frame"],e["evidence_frames"],e["vy"]) for e in extra])
        show(f"Combined + sparse max separation={gap}",merge(combined,extra,scale))
    print("\nExperiment on tuning interval; no inference, interpolation, MP4, or production changes.")


if __name__=="__main__":main()
