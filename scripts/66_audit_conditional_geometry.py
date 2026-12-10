"""Audit near-half geometry at retained and deferred bounce proposals, without inference.
Geometry is conditional on a real ground contact; all official verdicts stay UNKNOWN.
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
from pickvar.court import CourtHomography,COURT_W,NET_Y
edges_module=import_module("52_audit_line_edges")
kitchen_module=import_module("54_audit_near_kitchen_geometry")
geometry=import_module("55_audit_continuous_sidelines").classify
evaluate=import_module("32_compare_short_bounces").evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--review",required=True,type=Path)
    p.add_argument("--deferred-audit",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--view",action="store_true")
    a=p.parse_args()
    if a.output.resolve() in {x.resolve() for x in (a.report,a.review,a.deferred_audit)}:p.error("Separate output required")
    report=json.loads(a.report.read_text());review=json.loads(a.review.read_text())
    audit=json.loads(a.deferred_audit.read_text())
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    video=Path(report["video"]).expanduser().resolve()
    w,h=int(meta["width"]),int(meta["height"]);scale=max(w,h)/1280.
    if not review.get("review_complete") or Path(review["video"]).resolve()!=video or review["video_bytes"]!=video.stat().st_size or (review["width"],review["height"])!=(w,h):
        raise SystemExit("Review/source mismatch")
    lo,hi=review["review_start"],review["review_end"]
    proposals=run["bounce_v81"]
    events=[e for e in proposals["retained"]+proposals["deferred"] if lo<=e["frame"]<=hi]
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
            if valid:
                hom=CourtHomography(snap["projection"]["H"])
                edges=edges_module.audit_frame(im,snap["projection"],local_contrast=True)
                extra,reasons=kitchen_module.measure(im,hom,edges,scale,local_contrast=True)
                net=kitchen_module.net_reference(hom)
            def classify(point,band):
                if point is None:return unknown("contact_unavailable")
                if not valid:return unknown("geometry_unavailable")
                if net is None:return unknown("net_reference_unavailable")
                if kitchen_module.distance(net,point)<=max(10*scale,2*band):
                    return unknown("near_net_or_far_scope")
                return geometry(edges,extra,net,point,band,scale)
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
                         proxy_status=proxy.get("status","not_audited"),geometry=result,manual_geometry=reference,
                         sensitivity={str(b):classify(point,b)["geometric_status"] for b in bands},
                         verdict="UNKNOWN",ground_contact="unconfirmed",review_only=True)
                rows.append(row)
                print("Frame",f,"|",status,e.get("review_reason"),"| proxy:",row["proxy_status"],
                      "| geometry:",result["geometric_status"],result["reason"],
                      "| margin:",result.get("signed_margin_px",result.get("illustrative_margin_interval_px")),
                      "| manual:",reference["geometric_status"],"| final: UNKNOWN",flush=True)
                print("  edges:",{n:q.get("method") if q else None for n,q in edges.items()},
                      "| kitchen:",reasons,"| bands:",row["sensitivity"],flush=True)
                if not show:continue
                win="Conditional near geometry audit"
                cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1200,680)
                overlay=True
                while True:
                    vis=im.copy()
                    if overlay:
                        for group in (edges,extra):
                            for edge in group.values():
                                if not edge:continue
                                for side,color in (("negative_edge",(0,220,255)),("positive_edge",(255,80,200))):
                                    xy=np.rint(edge[side]["endpoints"]).astype(int)
                                    cv2.line(vis,tuple(xy[0]),tuple(xy[1]),color,1,cv2.LINE_AA)
                        if hom is not None:
                            pts=hom.court_to_image([[0,NET_Y],[COURT_W,NET_Y]])
                            if np.isfinite(pts).all() and np.max(np.abs(pts))<1e6:
                                pts=np.rint(pts).astype(int);cv2.line(vis,tuple(pts[0]),tuple(pts[1]),(160,160,160),1)
                        for xy,color in ((point,(0,255,0)),(click,(255,255,0))):
                            if xy is not None:cv2.drawMarker(vis,tuple(np.rint(xy).astype(int)),color,cv2.MARKER_CROSS,13,1)
                    for j,msg in enumerate([f"Frame {f} | {status} | conditional {result['geometric_status']} | final UNKNOWN",
                                             "Yellow/Pink edges | Green proxy | Cyan manual | V toggle | 1 aligned | L wrong | U unsure | D skip | Q close"]):
                        cv2.putText(vis,msg,(10,23+j*23),cv2.FONT_HERSHEY_SIMPLEX,.46,(0,0,0),4,cv2.LINE_AA)
                        cv2.putText(vis,msg,(10,23+j*23),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1,cv2.LINE_AA)
                    cv2.imshow(win,vis);key=cv2.waitKey(0)&255
                    if key in (27,ord("q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:
                        show=False;cv2.destroyAllWindows();break
                    if key==ord("v"):overlay=not overlay
                    if key in (ord("1"),ord("l"),ord("u")):
                        if not overlay:continue
                        row["visual_review"]={ord("1"):"aligned",ord("l"):"wrong_or_missing",ord("u"):"uncertain"}[key]
                        break
                    if key in (ord("d"),32):break
    finally:cap.release();cv2.destroyAllWindows()
    counts=Counter(row["geometry"]["geometric_status"] for row in rows)
    out=dict(video=str(video),rows=rows,conditional_counts=dict(counts),official_verdict_counts={"UNKNOWN":len(rows)},
             bands_px=bands,review_only=True,note="Conditional proxy geometry is not proof of bounce. Pixel bands are illustrative, not validated uncertainty. No promotion of deferred proposals.")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
    print("Conditional geometry:",dict(counts))
    print("Visual review:",[(r["frame"],r.get("visual_review")) for r in rows])
    print("Official verdicts:",out["official_verdict_counts"]);print("Saved:",a.output)

if __name__=="__main__":main()
