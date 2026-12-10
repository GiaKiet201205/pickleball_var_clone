"""Audit contact localization on existing V8.1/V8.2 reports and manual floor clicks.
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
    p.add_argument("--output",type=Path)
    p.add_argument("--no-write",action="store_true",help="Print only; never create a result file")
    p.add_argument("--deferred-audit",type=Path,help="Include deferred proposals and their already cached boxes")
    p.add_argument("--geometry-audit",type=Path,help="Optional existing script 66 report for diagnostic edge distances")
    a=p.parse_args()
    if a.no_write and a.output is not None:p.error("Use either --no-write or --output")
    if not a.no_write and a.output is None:p.error("--output required unless --no-write is set")
    if a.output is not None and a.output.resolve() in {p.resolve() for p in (a.report,a.review,a.deferred_audit,a.geometry_audit) if p is not None}:
        p.error("Separate output required")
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
    proposals=run["bounce_v81"]
    events=[e for e in proposals["retained"] if lo<=e["frame"]<=hi]
    proxy_rows={(int(q["frame"]),q["source"]):q for q in run.get("contact_proxy",{}).get("rows",[])}
    deferred_rows={}
    if a.deferred_audit is not None:
        deferred_rows={(int(q["frame"]),q["source"]):q for q in json.loads(a.deferred_audit.read_text())["rows"]}
        for e in proposals["deferred"]:
            if not lo<=e["frame"]<=hi:continue
            q=deferred_rows.get((int(e["frame"]),e["source"]))
            if q is not None:
                if q.get("candidate")!=e.get("image_xy") or q.get("deferred_reason")!=e.get("review_reason"):
                    raise SystemExit(f"Deferred audit mismatch: {e['frame']}")
            events.append(e)
    geometry_rows={}
    if a.geometry_audit is not None:
        saved=json.loads(a.geometry_audit.read_text())
        if Path(saved["video"]).expanduser().resolve()!=video:raise SystemExit("Geometry source mismatch")
        geometry_rows={(int(q["frame"]),q["source"],q["proposal_status"]):q for q in saved["rows"]}
    marks=[e for e in review["events"] if e["kind"]=="bounce"]
    uncertain=[e["frame"] for e in review["events"] if e["kind"]=="uncertain"]
    matched,fp,ignored=evaluate(events,marks,uncertain,3,15*scale)
    track={int(b["f"]):b for b in run["ball"] if b.get("state")=="det"}
    snapshots={int(k):v for k,v in run["near_paint"]["snapshots"].items()}
    rows=[];before=[];after=[];all_errors=[]
    proxy_errors=[];paired_proxy=[];paired_shifted=[]
    for j,(e,_) in sorted(matched.items()):
        m=marks[j];f=e["frame"];exact=float(e.get("frame_exact",f))
        span=next((s for s in spans if s["start"]<=f<=s["end"]),None)
        points=[b for k,b in track.items() if span is not None and span["start"]<=k<=span["end"] and abs(k-exact)<=max(4.,fps*.13)]
        fit=fit_contact_center(points,exact,fps)
        status=e.get("proposal_status","retained")
        key=(int(f),e["source"])
        proxy=(deferred_rows.get(key,{}).get("proxy",{}) if status=="deferred" else proxy_rows.get(key,{}))
        if proxy and (proxy.get("candidate_image_xy")!=e.get("image_xy") or proxy.get("source")!=e["source"]):
            raise SystemExit(f"Contact proxy mismatch: {f}")
        bottom=proxy.get("contact_image_xy") if proxy.get("status")=="proxy" else None
        center=proxy.get("measured_center")
        # Diagnostic only: carry the observed bbox offset to the fitted 2D
        # centre within one frame of that measurement. No ground proof and
        # no manual click is used to select the estimate.
        shifted=None
        if fit is not None and bottom is not None and center is not None:
            if abs(fit["contact_frame"]-proxy.get("contact_frame",f))<=1.0:
                shifted=[float(v) for v in np.asarray(fit["center_image_xy"])+np.asarray(bottom)-np.asarray(center)]
        snap_key=max((k for k in snapshots if k<=f),default=None)
        snap=snapshots.get(snap_key,{})
        projection=snap.get("projection")
        valid=(snap.get("state")=="REFINED" and projection is not None and span is not None
               and snap.get("scene_id")==span.get("scene_id") and snap_key>=span["start"]
               and f-snap_key<=max(1,round(fps*.25)))
        xy=m.get("image_xy");pred=e.get("image_xy")
        base_error=math.dist(pred,xy) if xy is not None and pred is not None else None
        fit_error=math.dist(fit["center_image_xy"],xy) if fit is not None and xy is not None else None
        proxy_error=math.dist(bottom,xy) if xy is not None and bottom is not None else None
        shifted_error=math.dist(shifted,xy) if xy is not None and shifted is not None else None
        if proxy_error is not None:proxy_errors.append(proxy_error)
        if proxy_error is not None and shifted_error is not None:
            paired_proxy.append(proxy_error);paired_shifted.append(shifted_error)
        edge_diagnostic=None
        g=geometry_rows.get((int(f),e["source"],status))
        if g is not None:
            if g.get("contact")!=bottom or g.get("manual_floor_click")!=xy:
                raise SystemExit(f"Geometry contact/reference mismatch: {f}")
            name=g["geometry"].get("nearest_limit_edge")
            line=(g.get("edges",{}).get(name) or {}).get("negative_edge",{}).get("line")
            if line is not None and g["geometry"].get("scope")=="service_v1":
                line=np.asarray(line,float)
                if line.shape==(3,) and np.isfinite(line).all() and np.linalg.norm(line[:2])>1e-8:
                    norm=float(np.linalg.norm(line[:2]))
                    def distance(p):
                        return None if p is None else round(float(line@np.r_[p,1.]/norm),3)
                    edge_diagnostic=dict(edge=name,cached_visual_review=g.get("visual_review"),
                        candidate=distance(pred),box_bottom=distance(bottom),
                        shifted_bottom=distance(shifted),manual=distance(xy))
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
        row.update(proposal_status=status,manual_frame_offset=int(m["frame"])-int(f),
                   candidate_frame_exact=exact,measured_support_frames=sorted(int(b["f"]) for b in points),
                   proposal_evidence_frames=e.get("evidence_frames"),
                   box_bottom=bottom,box_bottom_error_px=proxy_error,shifted_bottom=shifted,
                   shifted_bottom_error_px=shifted_error,edge_diagnostic=edge_diagnostic)
        rows.append(row)
        print("Frame",m["frame"],"|",e["source"],"| click:",xy,"| AI:",pred,
              "| error px:",row["candidate_error_px"],"| measured:",track.get(f) is not None,
              "| fit:",None if fit is None else [round(v,2) for v in fit["center_image_xy"]],
              "| fit error px:",row["fit_error_px"],"| geometry:",snap.get("state"),"age:",None if snap_key is None else f-snap_key)
        print("  status:",status,"| manual frame offset:",row["manual_frame_offset"],
              "| candidate exact:",round(exact,3),"| measured support:",row["measured_support_frames"],
              "| evidence frames:",row["proposal_evidence_frames"])
        print("  box bottom:",bottom,"| error:",proxy_error,
              "| fitted frame:",None if fit is None else round(fit["contact_frame"],3),
              "| shifted bottom:",shifted,"| shifted error:",shifted_error)
        if edge_diagnostic is not None:
            print("  Same measured edge signed distances (diagnostic only):",edge_diagnostic)
        if fit is None:
            print("  Existing measured two-leg fit unavailable; no extrapolation.")
        elif shifted is None:
            print("  No compatible cached bbox offset at fitted time; no bottom estimate.")
    summary=dict(matched=len(matched),false_positive=fp,missed=len(marks)-len(matched),ignored=ignored,
                 all_matched_error_px=stats(all_errors),paired_original_error_px=stats(before),
                 paired_fitted_center_error_px=stats(after),
                 fresh_review_geometry=sum(r["fresh_review_geometry"] for r in rows),
                 cached_box_bottom_error_px=stats(proxy_errors),
                 paired_box_bottom_error_px=stats(paired_proxy),
                 paired_shifted_bottom_error_px=stats(paired_shifted),
                 matched_deferred=sum(r["proposal_status"]=="deferred" for r in rows))
    out=dict(summary=summary,rows=rows,unmatched_manual_frames=[m["frame"] for j,m in enumerate(marks) if j not in matched],
             note="Manual clicks are reference estimates; fitted centre and shifted bbox bottom are diagnostic 2D proxies, not physical ground contact. Matching excludes large errors. Cached edge distances are not verified verdicts. No IN/OUT.")

    print("Summary:",summary)
    print("Unmatched manual frames:",out["unmatched_manual_frames"])
    print(out["note"])
    if a.deferred_audit is not None:
        print("Matching includes deferred candidates; unmatched proposals are not issued bounce calls.")
    if a.no_write:
        print("No output written.")
    else:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(out,indent=2))
        print("Saved:",a.output)

if __name__=="__main__":main()
