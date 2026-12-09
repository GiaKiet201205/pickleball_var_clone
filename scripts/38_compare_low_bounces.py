"""Experimental low-impact proposals on continuous measured tracks.

Compare image trajectory slope before/after an impulse and its subsequent
recovery. Horizontal displacement is used as the local path coordinate, so
a low bounce need not reverse image Y and irregular video timestamps do
not by themselves produce an impulse. These are review proposals only:
a 2D turn cannot establish floor contact or an IN/OUT decision.
"""
import argparse
import json
import math
from pathlib import Path
from importlib import import_module
import numpy as np

sparse=import_module("35_compare_sparse_bounces")
short=sparse.short


def low_proposals(track,spans,scale,min_conf=.30,min_drop=.65,min_recovery=.30):
    found=[]
    for span in spans:
        lo,hi=span["start"],span["end"]
        for f in range(lo+3,hi-5):
            frames=list(range(f-3,f+7))
            pts=[track.get(k) for k in frames]
            if any(p is None or p.get("state")!="det" or p.get("conf",0)<min_conf for p in pts):
                continue
            if len({p.get("seg") for p in pts})!=1:continue
            xy=np.asarray([[p["x"],p["y"]] for p in pts],float)
            if not np.isfinite(xy).all():continue
            dx=np.diff(xy[:,0]);direction=np.sign(xy[-1,0]-xy[0,0])
            if not direction:continue
            travel=dx*direction
            if np.min(travel)<-.3*scale or np.max(travel)>12*scale:continue
            d=[float(np.sum(travel[i:i+3])) for i in (0,3,6)]
            if min(d)<2.4*scale or max(d)>2.5*min(d):continue
            # The three sections are measured directly, with no filled gaps.
            a,b,c=[float((xy[i+3,1]-xy[i,1])/d[j]) for j,i in enumerate((0,3,6))]
            drop=a-b;recovery=c-b
            if a<.35 or b>.55*a or drop<min_drop or recovery<min_recovery:continue
            if abs(b)>2.5 or abs(a)>4.0 or abs(c)>4.0:continue
            # Require an abrupt change across the centre, not just gradual
            # curvature across nine frames. Small image-y changes are allowed.
            local_in=(xy[3,1]-xy[2,1])/max(.4*scale,travel[2])
            local_out=(xy[4,1]-xy[3,1])/max(.4*scale,travel[3])
            local_drop=float(local_in-local_out)
            if local_drop<.25:continue
            found.append(dict(frame=f,image_xy=xy[3].tolist(),
                source="low_measured_impulse",score=drop+.35*recovery+.15*local_drop,
                slopes=[round(a,3),round(b,3),round(c,3)],
                local_drop=round(local_drop,3),evidence_frames=frames))
    kept=[]
    for e in sorted(found,key=lambda p:p["score"],reverse=True):
        if not any(abs(e["frame"]-q["frame"])<=4 and
                   math.dist(e["image_xy"],q["image_xy"])<=20*scale for q in kept):
            kept.append(e)
    return sorted(kept,key=lambda p:p["frame"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--reviews",required=True,nargs="+",type=Path)
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    scale=max(meta["width"],meta["height"])/1280.
    raw={int(p["frame"]):p["candidates"] for p in report["per_frame"]}
    track={int(p["f"]):p for p in run["ball"]}
    for path in a.reviews:
        review=json.loads(path.read_text())
        if not review.get("review_complete"):raise SystemExit(f"Incomplete review: {path}")
        if (Path(report["video"]).expanduser().resolve()!=Path(review["video"]).expanduser().resolve()
            or (int(meta["width"]),int(meta["height"]))!=(review["width"],review["height"])):
            raise SystemExit(f"Source/dimensions differ: {path}")
        lo,hi=review["review_start"],review["review_end"]
        if not all(f in raw for f in range(lo,hi+1)):raise SystemExit("Review outside cache")
        spans=meta.get("analysis_spans") or [dict(start=lo,end=hi)]
        spans=[dict(start=max(lo,int(s["start"])),end=min(hi,int(s["end"])))
               for s in spans if int(s["end"])>=lo and int(s["start"])<=hi]
        marks=[e for e in review["events"] if e["kind"]=="bounce"]
        uncertain=[e["frame"] for e in review["events"] if e["kind"]=="uncertain"]
        base=[e for e in run["events"] if e["type"]=="bounce" and lo<=e["frame"]<=hi
              and e.get("ground_contact") in ("confirmed","estimated")]
        turns=short.proposals(raw,spans,.15,1.5*scale,45*scale)
        extra=sparse.sparse_proposals(raw,spans,8,scale)
        baseline=sparse.merge(sparse.merge(base,turns,scale),extra,scale)
        rejected=[e for e in run["events"] if e.get("type")=="bounce" and lo<=e["frame"]<=hi
                  and e.get("ground_contact")=="rejected"]
        def show(name,events):
            m,fp,ignored=short.evaluate(events,marks,uncertain,3,15*scale)
            used={id(e) for e,d in m.values()}
            print(f"{name}: total={len(events)} TP={len(m)} FP={fp} FN={len(marks)-len(m)} ignored={ignored}")
            print("  matched:",[(marks[j]["frame"],e["frame"],round(d,1) if d is not None else None)
                              for j,(e,d) in sorted(m.items())])
            print("  missed:",[e["frame"] for j,e in enumerate(marks) if j not in m])
            print("  unmatched:",[e["frame"] for e in events if id(e) not in used
                                  and not any(abs(e["frame"]-u)<=3 for u in uncertain)])
        print(f"\nReview {lo}-{hi} | true={len(marks)} uncertain={len(uncertain)}")
        show("Saved accepted + short + sparse BEFORE V5 filters",baseline)
        show("Rejected events (diagnostic only)",rejected)
        print("  rejected reasons:",[(e["frame"],e.get("source"),e.get("ground_evidence")) for e in rejected])
        for drop in (.65,1.0):
            low=low_proposals(track,spans,scale,min_drop=drop)
            print(f"\nLow impulse min_drop={drop}; conf>=.30; ten measured samples")
            print("  proposals:",[(e["frame"],e["slopes"],e["local_drop"]) for e in low])
            show("Low only",low)
            novel=[e for e in low if not any(abs(e["frame"]-b["frame"])<=3 and b.get("image_xy") is not None
                       and math.dist(e["image_xy"],b["image_xy"])<=15*scale for b in baseline)]
            show("New candidates not overlapping existing proposals",novel)
            show("Combined BEFORE V5 filters",sparse.merge(baseline,low,scale))
    print("\nReview proposals only. No video decoding, inference, training, or production changes.")
    print("A low projected impulse is not a verified floor impact. Both intervals now inform development.")


if __name__=="__main__":main()
