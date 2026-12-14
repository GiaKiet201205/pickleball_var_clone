"""Audit real labelled bounces against the app's exported result.json.

Usage: python scripts/bounce_funnel.py result.json labels.json
labels.json: [frame,...] or {"labels":[...],"truth_xy":{"frame":[x,y],...}}
No images or videos are created. Candidate coverage without truth_xy is
an upper bound; false detections are not proof of a ball.
"""
import argparse
import json
import math


def match_events(labels, events, tol):
    pairs=[]
    for i,g in enumerate(labels):
        for j,e in enumerate(events):
            f=e.get("ground_frame",e.get("frame_exact",e.get("frame")))
            if f is not None and abs(float(f)-g)<=tol:
                pairs.append((abs(float(f)-g),i,j))
    matched={};used=set()
    for _,i,j in sorted(pairs):
        if i not in matched and j not in used:
            matched[i]=j;used.add(j)
    return matched,used


def diagnose(data, labels, truth_xy=None, win=10, min_pts=4,tol=3.,match_px=6.):
    raw=data["raw"];path=data["path"]
    events=[e for e in data["events"] if e.get("type")=="bounce" and e.get("verdict") in ("IN","OUT")]
    candidates=[e for e in data.get("ground_candidates",[]) if e.get("ground_contact") in ("confirmed","estimated")]
    rf=set();pf=set()
    known={int(k):v for k,v in (truth_xy or {}).items()}
    def matches(f,x,y):
        return f not in known or math.hypot(x-known[f][0],y-known[f][1])<=match_px
    for key,points in raw.items():
        f=int(key)
        if any(matches(f,p[0],p[1]) for p in points):rf.add(f)
    for p in path:
        if p.get("state")=="det" and matches(int(p["f"]),p["x"],p["y"]):pf.add(int(p["f"]))
    matched,used=match_events(labels,events,tol)
    ground,_=match_events(labels,candidates,tol)
    rows=[]
    for i,g in enumerate(labels):
        side=lambda frames:(sum(g-win<=f<g for f in frames),sum(g<f<=g+win for f in frames))
        det,track=side(rf),side(pf)
        reason=""
        if i in matched:kind="published"
        elif i in ground:
            kind="ground_detected_but_withheld"
            event=candidates[ground[i]]
            reason=event.get("line_call_reason") or event.get("line_call_status") or "unclassified"
        elif min(det)<min_pts:kind="detector_gap"
        elif min(track)<min_pts:kind="tracker_gap"
        else:kind="event_detector_miss"
        rows.append(dict(frame=g,category=kind,detector=det,measured_track=track,reason=reason))
    return rows,len(used),len(events)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result");parser.add_argument("labels")
    parser.add_argument("--tol",type=float,default=3.)
    args=parser.parse_args()
    with open(args.result,encoding="utf-8") as f:result=json.load(f)
    with open(args.labels,encoding="utf-8") as f:truth=json.load(f)
    labels=truth if isinstance(truth,list) else truth["labels"]
    coords=None if isinstance(truth,list) else truth.get("truth_xy")
    data=result.get("bounce_funnel",result)
    rows,tp,total=diagnose(data,labels,coords,tol=args.tol)
    from collections import Counter
    print("Ground truth:",len(labels),"Published matches:",tp,"Published events:",total)
    print("Recall:",round(tp/max(1,len(labels)),3),"Precision:",round(tp/max(1,total),3))
    print("Counts:",dict(Counter(r["category"] for r in rows)))
    if not coords:print("WARNING: detector candidate coverage is an upper bound; no truth coordinates.")
    for r in rows:
        if r["category"]!="published":print(r)
    print("Recovery:",data.get("recovery",{}))
    print("Rejections:",data.get("rejections",{}))


if __name__=="__main__":main()
