"""Audit contact localization on existing V8.1 reports and manual floor clicks.
No inference, training, video export, geometry mutation or line decisions.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from importlib import import_module
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.contact_localization import fit_contact_center
from pickvar.court import CourtHomography
evaluate=import_module("32_compare_short_bounces").evaluate

def stats(values):
    if not values:return None
    return dict(n=len(values),median=round(float(np.median(values)),2),
                mean=round(float(np.mean(values)),2),max=round(float(max(values)),2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--review",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    report=json.loads(a.report.read_text());review=json.loads(a.review.read_text())
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    video=Path(report["video"]).expanduser().resolve()
    if not review.get("review_complete"):raise SystemExit("Complete review required")
    if (Path(review["video"]).expanduser().resolve()!=video or review["video_bytes"]!=video.stat().st_size
        or (review["width"],review["height"])!=(meta["width"],meta["height"])):
        raise SystemExit("Report/review video or dimensions mismatch")
    if "bounce_v81" not in run or "near_paint" not in run:raise SystemExit("Use integrated V8.1 + near paint report")
    lo,hi=review["review_start"],review["review_end"]
    if lo<meta.get("first_frame",0) or hi>=meta.get("first_frame",0)+meta["n_frames_processed"]:
        raise SystemExit("Review outside report")
    fps=meta["fps"];scale=max(meta["width"],meta["height"])/1280.
    spans=meta["analysis_spans"]
    events=[e for e in run["bounce_v81"]["retained"] if lo<=e["frame"]<=hi]
    marks=[e for e in review["events"] if e["kind"]=="bounce"]
    uncertain=[e["frame"] for e in review["events"] if e["kind"]=="uncertain"]
    matched,fp,ignored=evaluate(events,marks,uncertain,3,15*scale)
    track={int(b["f"]):b for b in run["ball"] if b.get("state")=="det"}
    snapshots={int(k):v for k,v in run["near_paint"]["snapshots"].items()}
    rows=[];before=[];after=[];all_errors=[]
    for j,(e,_) in sorted(matched.items()):
        m=marks[j];f=e["frame"];exact=float(e.get("frame_exact",f))
        span=next((s for s in spans if s["start"]<=f<=s["end"]),None)
        points=[b for k,b in track.items() if span is not None and span["start"]<=k<=span["end"] and abs(k-exact)<=max(4.,fps*.13)]
        fit=fit_contact_center(points,exact,fps)
        snap_key=max((k for k in snapshots if k<=f),default=None)
        snap=snapshots.get(snap_key,{})
        projection=snap.get("projection")
        valid=(snap.get("state")=="REFINED" and projection is not None and span is not None
               and snap.get("scene_id")==span.get("scene_id") and snap_key>=span["start"]
               and f-snap_key<=max(1,round(fps*.25)))
        xy=m.get("image_xy");pred=e.get("image_xy")
        base_error=math.dist(pred,xy) if xy is not None and pred is not None else None
        fit_error=math.dist(fit["center_image_xy"],xy) if fit is not None and xy is not None else None
        if base_error is not None:all_errors.append(base_error)
        if base_error is not None and fit_error is not None:before.append(base_error);after.append(fit_error)
        row=dict(manual_frame=m["frame"],candidate_frame=f,source=e["source"],
                 manual_floor_click=xy,candidate_image_xy=pred,
                 candidate_error_px=round(base_error,2) if base_error is not None else None,
                 candidate_minus_manual_xy=[round(pred[i]-xy[i],2) for i in range(2)] if base_error is not None else None,
                 measured_at_frame=track.get(f),fit=fit,
                 fit_error_px=round(fit_error,2) if fit_error is not None else None,
                 paint_snapshot_frame=snap_key,paint_snapshot_state=snap.get("state"),
                 fresh_review_geometry=bool(valid),verdict="UNKNOWN")
        rows.append(row)
        print("Frame",m["frame"],"|",e["source"],"| click:",xy,"| AI:",pred,
              "| error px:",row["candidate_error_px"],"| measured:",track.get(f) is not None,
              "| fit:",None if fit is None else [round(v,2) for v in fit["center_image_xy"]],
              "| fit error px:",row["fit_error_px"],"| geometry:",snap.get("state"),"age:",None if snap_key is None else f-snap_key)
    summary=dict(matched=len(matched),false_positive=fp,missed=len(marks)-len(matched),ignored=ignored,
                 all_matched_error_px=stats(all_errors),paired_original_error_px=stats(before),
                 paired_fitted_center_error_px=stats(after),
                 fresh_review_geometry=sum(r["fresh_review_geometry"] for r in rows))
    out=dict(summary=summary,rows=rows,unmatched_manual_frames=[m["frame"] for j,m in enumerate(marks) if j not in matched],
             note="Manual clicks are reference estimates; fitted ball centre is NOT physical ground contact. Matching excludes large errors. No IN/OUT.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,indent=2))
    print("Summary:",summary)
    print("Unmatched manual frames:",out["unmatched_manual_frames"])
    print(out["note"])
    print("Saved:",a.output)

if __name__=="__main__":main()
