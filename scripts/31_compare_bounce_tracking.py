"""Compare short-track retention and recovery on cached detector candidates.

This is an approximate replay: the raw diagnostic pass is not identical to
the actual pipeline. Contact-point proximity is not a bounce detector score.
No inference or video export.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path
from importlib import import_module

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.config import load_config
from pickvar.tracker import BallTracker,finalize_track
evaluate=import_module("25_score_tracking").evaluate


def replay(report,profile,cfg):
    run=report["pipeline"][profile]
    meta=run["meta"]
    raw={int(p["frame"]):p["candidates"] for p in report["per_frame"]}
    start=int(meta.get("first_frame",0))
    spans=meta.get("analysis_spans") or [dict(start=start,end=start+int(meta["n_frames_processed"])-1)]
    result=[]
    for span in spans:
        tracker=BallTracker(**cfg)
        tracker.set_frame_size(meta["width"],meta["height"])
        obs=[]
        for f in range(int(span["start"]),int(span["end"])+1):
            p=tracker.update(f,raw.get(f,[]))
            if p is not None:obs.append(p)
        result.extend(finalize_track(obs,cfg["max_interp"],cfg["min_seg_len"]))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--review",type=Path,required=True)
    p.add_argument("--labels",type=Path,default=Path("data/labels/side"))
    p.add_argument("--profile",default="unfiltered")
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    review=json.loads(a.review.read_text())
    original=report["pipeline"][a.profile]
    meta=original["meta"]
    if (Path(report["video"]).expanduser().resolve()!=Path(review["video"]).expanduser().resolve()
        or (int(meta["width"]),int(meta["height"]))!=(review["width"],review["height"])):
        raise SystemExit("Report/review source or dimensions differ")
    if not review.get("review_complete"):raise SystemExit("Complete manual review first")
    marks=[e for e in review["events"] if e["kind"]=="bounce"]
    cfg=dict(load_config()["analyze"]["tracker"])
    cfg.update(report.get("tracker_config",{}))
    stem=re.sub(r"[^0-9A-Za-z_-]+","-",Path(report["video"]).stem).strip("-") or "video"
    print("Approximate cached replay. Contact distances are center-to-labeled-floor distances at the exact labeled frame.")
    print("Variant                     correct wrong missing    P      R     F1   contact distances(px)")
    print("Contact frames:",[e["frame"] for e in marks])
    def show(name,ball):
        report["pipeline"][a.profile]=dict(original,ball=ball)
        c=evaluate(report,a.profile,a.labels,stem,3.)
        tp=c["track_correct"];fp=c["track_wrong_positive"]+c["track_false_negative_frame"];fn=c["positive"]-tp
        def pc(n,d):return f"{100*n/d:5.1f}" if d else "  N/A"
        track={int(p["f"]):p for p in ball}
        ds=[]
        for e in marks:
            point=track.get(int(e["frame"]))
            xy=e.get("image_xy")
            ds.append(f"{math.dist([point['x'],point['y']],xy):.1f}:{point['state']}" if point and xy is not None else "-")
        print(f"{name:27} {tp:7} {fp:5} {c['track_missing']:7} {pc(tp,tp+fp)} {pc(tp,tp+fn)} {pc(2*tp,2*tp+fp+fn)}   {' '.join(ds)}")
    show("saved pipeline",original["ball"])
    for missed in [10,6,4]:
        for length in [4,3,2]:
            trial=dict(cfg,max_missed=missed,min_seg_len=length)
            show(f"missed{missed}/minseg{length}",replay(report,a.profile,trial))
    report["pipeline"][a.profile]=original
    print("Contact distance alone cannot verify a true bounce. Validate any candidate in the real pipeline.")


if __name__=="__main__":main()
