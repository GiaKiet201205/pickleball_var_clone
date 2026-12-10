"""Audit near-half geometry at retained and deferred bounce proposals, without inference.
Geometry is conditional on a real ground contact; no official calls are issued.
"""
import argparse
import bisect
import json
import math
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.court import CourtHomography,COURT_W,COURT_L,NET_Y
edges_module=import_module("52_audit_line_edges")
kitchen_module=import_module("54_audit_near_kitchen_geometry")
geometry=import_module("55_audit_continuous_sidelines").classify
evaluate=import_module("32_compare_short_bounces").evaluate


def inferred_kitchen_edges(edges, kitchen, net):
    """Display-only continuation of measured service edges to the projected net."""
    result = {}
    if net is None:
        return result
    for name in ("left", "right"):
        if kitchen.get(name) is not None or not edges.get(name):
            continue
        pair = {}
        for side in ("negative_edge", "positive_edge"):
            edge = edges[name][side]
            segment = np.asarray(edge["endpoints"], float)
            if segment.shape != (2, 2) or not np.isfinite(segment).all():
                break
            join, other = segment[::-1] if name == "left" else segment
            direction = join - other
            length2 = float(direction @ direction)
            intersection = np.cross(np.asarray(edge["line"], float), np.asarray(net, float))
            if length2 <= 1e-8 or not np.isfinite(intersection).all() or abs(intersection[2]) <= 1e-8:
                break
            end = intersection[:2] / intersection[2]
            t = float((end - join) @ direction / length2)
            if not np.isfinite(end).all() or not 0 < t <= 2 or np.max(np.abs(end)) >= 1e6:
                break
            pair[side] = [join.tolist(), end.tolist()]
        if len(pair) == 2:
            result[name] = pair
    return result


def draw_dashed(image, endpoints, color):
    a, b = np.asarray(endpoints, float)
    length = float(np.linalg.norm(b - a))
    if length <= 0:
        return
    direction = (b - a) / length
    for start in np.arange(0, length, 10):
        p = np.rint(a + direction * start).astype(int)
        q = np.rint(a + direction * min(start + 5, length)).astype(int)
        cv2.line(image, tuple(p), tuple(q), color, 1, cv2.LINE_AA)


def reviewed_status(row):
    # Preserve the raw estimate but never count a rejected or unreviewed
    # observation as visually verified geometry.
    if row.get("visual_review") != "aligned":
        return "UNKNOWN"
    return row["geometry"]["geometric_status"]


def far_projection(projection):
    """Rotate court coordinates 180 degrees, preserving image winding.

    The far baseline becomes y=0 and the far kitchen becomes NVZ_Y0.
    The existing near-half edge fitter/classifier can then be reused.
    The projected far paint is only a search seed, never measured evidence.
    """
    rotate=np.array([[-1.,0.,COURT_W],[0.,-1.,COURT_L],[0.,0.,1.]])
    return dict(projection,H=(rotate@np.asarray(projection["H"],float)).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--review",required=True,type=Path)
    p.add_argument("--deferred-audit",type=Path,help="Optional cached deferred evidence; omit for retained-only audits")
    p.add_argument("--output",type=Path)
    p.add_argument("--view",action="store_true")
    p.add_argument("--frames",nargs="+",type=int,help="Only audit these candidate frames")
    p.add_argument("--full-court",action="store_true",help="Experimental: independently measure far-half paint using rotated court coordinates")
    p.add_argument("--no-write",action="store_true",help="Print and optionally display in RAM; do not save any output")
    a=p.parse_args()
    if a.no_write and a.output is not None:p.error("Use either --no-write or --output")
    if not a.no_write and a.output is None:p.error("--output is required unless --no-write is set")
    if a.output is not None and a.output.resolve() in {x.resolve() for x in (a.report,a.review,a.deferred_audit) if x is not None}:p.error("Separate output required")
    report=json.loads(a.report.read_text());review=json.loads(a.review.read_text())
    audit=json.loads(a.deferred_audit.read_text()) if a.deferred_audit is not None else {"rows":[]}
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    video=Path(report["video"]).expanduser().resolve()
    w,h=int(meta["width"]),int(meta["height"]);scale=max(w,h)/1280.
    if not review.get("review_complete") or Path(review["video"]).resolve()!=video or review["video_bytes"]!=video.stat().st_size or (review["width"],review["height"])!=(w,h):
        raise SystemExit("Review/source mismatch")
    lo,hi=review["review_start"],review["review_end"]
    proposals=run["bounce_v81"]
    selected_proposals=proposals["retained"]+(proposals.get("deferred",[]) if a.deferred_audit is not None else [])
    events=[e for e in selected_proposals if lo<=e["frame"]<=hi]
    print("Proposal scope:", "retained + deferred" if a.deferred_audit is not None else "retained only",flush=True)
    # Retained contacts are already saved. Deferred contacts are from the
    # independent exact-frame audit. Never turn either into ground proof.
    retained={int(q["frame"]):q for q in run["contact_proxy"]["rows"]}
    deferred={int(q["frame"]):q for q in audit["rows"]}
    for e in events:
        f=int(e["frame"])
        if e["proposal_status"]=="deferred" and f in deferred:
            q=deferred[f]
            if q["candidate"]!=e["image_xy"] or q["source"]!=e["source"] or q["deferred_reason"]!=e["review_reason"]:
                raise SystemExit(f"Deferred audit mismatch: {f}")
    marks=[q for q in review["events"] if q["kind"]=="bounce"]
    uncertain=[q["frame"] for q in review["events"] if q["kind"]=="uncertain"]
    matched,_,_=evaluate(events,marks,uncertain,3,15*scale)
    labels={id(e):marks[i] for i,(e,_) in matched.items()}
    snaps={int(k):v for k,v in run["near_paint"]["snapshots"].items()};keys=sorted(snaps)
    spans=meta["analysis_spans"];bands=[3*scale,5*scale,8*scale]
    wanted={}
    for e in events:wanted.setdefault(int(e["frame"]),[]).append(e)
    if a.frames is not None:
        requested=set(a.frames)
        missing=requested-set(wanted)
        if missing:raise SystemExit(f"Requested candidate frames not found: {sorted(missing)}")
        wanted={f:items for f,items in wanted.items() if f in requested}
    if not wanted:raise SystemExit("No events")
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit("Cannot open video")
    rows=[];show=a.view
    def unknown(reason):return dict(geometric_status="UNKNOWN",reason=reason)
    try:
        for f in range(max(wanted)+1):
            ok,im=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            if f not in wanted:continue
            if im.shape[:2]!=(h,w):raise RuntimeError("Dimensions mismatch")
            i=bisect.bisect_right(keys,f)-1;k=keys[i] if i>=0 else None
            snap=snaps.get(k,{})
            span=next((s for s in spans if s["start"]<=f<=s["end"]),None)
            valid=(k is not None and snap.get("state")=="REFINED" and snap.get("projection") is not None
                   and span is not None and span["start"]<=k and snap["scene_id"]==span["scene_id"]
                   and f-k<=max(1,round(meta["fps"]*.25)))
            edges={};extra={};reasons={};net=None;hom=None
            far_edges={};far_extra={};far_reasons={};far_net=None;far_inferred={};far_attempted=False
            if valid:
                hom=CourtHomography(snap["projection"]["H"])
                edges=edges_module.audit_frame(im,snap["projection"],local_contrast=True)
                extra,reasons=kitchen_module.measure(im,hom,edges,scale,local_contrast=True)
                net=kitchen_module.net_reference(hom)
            inferred=inferred_kitchen_edges(edges,extra,net)
            if a.full_court and valid and net is not None:
                # Do not spend time measuring far paint for a near-only event.
                frame_points=[]
                for event in wanted[f]:
                    pp=(retained.get(f,{}) if event["proposal_status"]=="retained" else deferred.get(f,{}).get("proxy",{}))
                    if pp.get("status")=="proxy":
                        frame_points.append(pp.get("contact_image_xy"))
                    mark=labels.get(id(event))
                    if mark is not None:frame_points.append(mark.get("image_xy"))
                far_attempted=any(p is not None and kitchen_module.distance(net,p)<0 for p in frame_points)
                if far_attempted:
                    rotated=far_projection(snap["projection"])
                    far_hom=CourtHomography(rotated["H"])
                    far_edges=edges_module.audit_frame(im,rotated,local_contrast=True)
                    far_extra,far_reasons=kitchen_module.measure(im,far_hom,far_edges,scale,local_contrast=True)
                    far_net=kitchen_module.net_reference(far_hom)
                    far_inferred=inferred_kitchen_edges(far_edges,far_extra,far_net)
            def classify(point,band):
                if point is None:return unknown("contact_unavailable")
                if not valid:return unknown("geometry_unavailable")
                if net is None:return unknown("net_reference_unavailable")
                d=kitchen_module.distance(net,point)
                guard=max(10*scale,2*band)
                if a.full_court and d < -guard:
                    if far_net is None:return dict(unknown("far_geometry_unavailable"),court_half="far")
                    if kitchen_module.distance(far_net,point)<=guard:
                        return dict(unknown("far_net_reference_conflict"),court_half="far")
                    return dict(geometry(far_edges,far_extra,far_net,point,band,scale),court_half="far")
                if d<=guard:
                    return unknown("near_net_or_far_scope")
                return dict(geometry(edges,extra,net,point,band,scale),court_half="near") if a.full_court else geometry(edges,extra,net,point,band,scale)
            for e in wanted[f]:
                status=e["proposal_status"]
                proxy=retained.get(f,{}) if status=="retained" else deferred.get(f,{}).get("proxy",{})
                if proxy and (proxy.get("candidate_image_xy")!=e["image_xy"] or proxy.get("source")!=e["source"]):
                    raise SystemExit(f"Contact mismatch: {f}")
                point=proxy.get("contact_image_xy") if proxy.get("status")=="proxy" else None
                manual=labels.get(id(e));click=manual.get("image_xy") if manual else None
                result=classify(point,bands[1]);reference=classify(click,bands[1])
                row=dict(frame=f,source=e["source"],proposal_status=status,deferred_reason=e.get("review_reason"),
                         contact=point,manual_floor_click=click,matched_manual_bounce=manual is not None,
                         snapshot_frame=k,edges=edges,kitchen_edges=extra,kitchen_edge_measurement=reasons,
                         inferred_kitchen_display_only=inferred,
                         proxy_status=proxy.get("status","not_audited"),geometry=result,manual_geometry=reference,
                         sensitivity={str(b):classify(point,b)["geometric_status"] for b in bands},
                         verdict="UNKNOWN",ground_contact="unconfirmed",review_only=True)
                if a.full_court:
                    row["far_half_audit"]=dict(attempted=far_attempted,edges=far_edges,kitchen_edges=far_extra,
                        kitchen_edge_measurement=far_reasons,inferred_display_only=far_inferred,
                        side_names="rotated court: left/right are reversed relative to near camera")
                rows.append(row)
                print("Frame",f,"|",status,e.get("review_reason"),"| proxy:",row["proxy_status"],
                      "| geometry:",result["geometric_status"],result["reason"],
                      "| margin:",result.get("signed_margin_px",result.get("illustrative_margin_interval_px")),
                      "| manual:",reference["geometric_status"],"| official call: withheld",flush=True)
                print("  edges:",{n:q.get("method") if q else None for n,q in edges.items()},
                      "| kitchen:",reasons,"| inferred display:",list(inferred),"| bands:",row["sensitivity"],flush=True)
                if a.full_court:
                    print("  half:",result.get("court_half"),"| manual half:",reference.get("court_half"),
                          "| far attempted:",far_attempted,"| far edges:",
                          {n:q.get("method") if q else None for n,q in far_edges.items()},
                          "| far kitchen:",far_reasons,flush=True)
                if not show:continue
                win="Conditional near geometry audit"
                cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1200,680)
                overlay=True
                show_inferred=True
                while True:
                    vis=im.copy()
                    if overlay:
                        for group in (edges,extra,far_edges,far_extra):
                            for edge in group.values():
                                if not edge:continue
                                for side,color in (("negative_edge",(0,220,255)),("positive_edge",(255,80,200))):
                                    xy=np.rint(edge[side]["endpoints"]).astype(int)
                                    cv2.line(vis,tuple(xy[0]),tuple(xy[1]),color,1,cv2.LINE_AA)
                        if show_inferred:
                            for pair in list(inferred.values())+list(far_inferred.values()):
                                for side,color in (("negative_edge",(0,140,255)),("positive_edge",(255,180,60))):
                                    draw_dashed(vis,pair[side],color)
                        if hom is not None:
                            pts=hom.court_to_image([[0,NET_Y],[COURT_W,NET_Y]])
                            if np.isfinite(pts).all() and np.max(np.abs(pts))<1e6:
                                pts=np.rint(pts).astype(int);cv2.line(vis,tuple(pts[0]),tuple(pts[1]),(160,160,160),1)
                        for xy,color in ((point,(0,255,0)),(click,(255,255,0))):
                            if xy is not None:cv2.drawMarker(vis,tuple(np.rint(xy).astype(int)),color,cv2.MARKER_CROSS,13,1)
                    for j,msg in enumerate([f"Frame {f} | {status} | diagnostic {result['geometric_status']} | no official call",
                                             "Solid yellow/pink = measured | Dashed orange/blue = inferred | Green proxy | Cyan manual",
                                             "V overlay | I inferred toggle | A aligned | L wrong | U unsure | D skip | Q close"]):
                        cv2.putText(vis,msg,(10,23+j*23),cv2.FONT_HERSHEY_SIMPLEX,.46,(0,0,0),4,cv2.LINE_AA)
                        cv2.putText(vis,msg,(10,23+j*23),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1,cv2.LINE_AA)
                    cv2.imshow(win,vis);key=cv2.waitKey(0)&255
                    if key in (27,ord("q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:
                        show=False;cv2.destroyAllWindows();break
                    if key==ord("v"):overlay=not overlay
                    if key==ord("i"):show_inferred=not show_inferred
                    if key in (ord("a"),ord("l"),ord("u")):
                        if not overlay:continue
                        if key==ord("a") and (inferred or far_inferred) and not show_inferred:
                            continue
                        row["visual_review"]={ord("a"):"aligned",ord("l"):"wrong_or_missing",ord("u"):"uncertain"}[key]
                        break
                    if key in (ord("d"),32):break
    finally:cap.release();cv2.destroyAllWindows()
    raw_counts=Counter(row["geometry"]["geometric_status"] for row in rows)
    # Diagnostic geometry candidates only. No manual mark is used to choose a
    # code. Agreement across illustrative bands does not establish ground proof.
    codes={"IN":1,"OUT":2}
    binary_candidates=Counter()
    binary_aligned=Counter()
    binary_comparisons=Counter()
    for row in rows:
        status=row["geometry"]["geometric_status"]
        if (row["proposal_status"]=="retained" and status in codes
                and set(row["sensitivity"].values())=={status}):
            code=codes[status]
            row["diagnostic_binary_code"]=code
            binary_candidates[code]+=1
            if row.get("visual_review")=="aligned":binary_aligned[code]+=1
            manual_status=row["manual_geometry"]["geometric_status"]
            if manual_status in codes:
                binary_comparisons[(code,codes[manual_status])]+=1
    for row in rows:
        row["reviewed_geometric_status"]=reviewed_status(row)
    counts=Counter(row["reviewed_geometric_status"] for row in rows)
    out=dict(video=str(video),rows=rows,conditional_counts=dict(counts),raw_conditional_counts=dict(raw_counts),
             official_verdict_counts={},withheld_count=len(rows),
             diagnostic_binary_counts=dict(binary_candidates),diagnostic_binary_aligned_counts=dict(binary_aligned),
             bands_px=bands,full_court_experimental=a.full_court,review_only=True,note="Conditional proxy geometry is not proof of bounce. Pixel bands are illustrative, not validated uncertainty. Inferred edges are display-only and no deferred proposal is promoted. Row verdict UNKNOWN is an internal audit sentinel, not an issued call.")
    print("Raw conditional geometry:",dict(raw_counts))
    print("Visually reviewed conditional geometry:",dict(counts))
    print("Visual review:",[(r["frame"],r.get("visual_review")) for r in rows])
    print("Stable binary geometry candidates (not calls; 1=IN, 2=OUT):",dict(binary_candidates))
    print("Visually aligned binary geometry candidates:",dict(binary_aligned))
    print("Candidate/manual geometry comparison:",dict(binary_comparisons))
    print("Binary candidate frames:",[(r["frame"],r["diagnostic_binary_code"]) for r in rows if "diagnostic_binary_code" in r])
    print("Official verdicts:",out["official_verdict_counts"],"| withheld:",len(rows))
    if a.no_write:
        print("No output written.")
    else:
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
        print("Saved:",a.output)

if __name__=="__main__":main()
