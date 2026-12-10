"""Extend review geometry through near kitchen using directly measured sidelines.
Preserve V1 service-area classification. No YOLO, no official verdicts.
"""
import argparse
import json
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.court import CourtHomography,COURT_W,NVZ_Y0,NET_Y
fit_edges=import_module("52_audit_line_edges").fit_edges
geometry_v1=import_module("53_audit_boundary_geometry").geometry


def distance(line,p):
    l=np.asarray(line,float);n=float(np.linalg.norm(l[:2]))
    return float(l@np.r_[p,1.]/n)


def net_reference(h):
    p,q=h.court_to_image([[0,NET_Y],[COURT_W,NET_Y]])
    mid=h.court_to_image([[COURT_W/2,NVZ_Y0]])[0]
    line=np.cross(np.r_[p,1.],np.r_[q,1.])
    n=float(np.linalg.norm(line[:2]))
    if not np.isfinite(line).all() or n<1e-8:return None
    line/=n
    if distance(line,mid)<0:line=-line
    return line.tolist()


def measure(image,h,edges,scale,local_contrast=False):
    # Both segments are independently remeasured, not extended from baseline.
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[:,:,1]
    # Match the V1 winding: left points from baseline toward net; right
    # points from net toward baseline, so positive points into the court.
    segments={"left":h.court_to_image([[0,NVZ_Y0],[0,NET_Y]]),
              "right":h.court_to_image([[COURT_W,NET_Y],[COURT_W,NVZ_Y0]])}
    out={};reasons={}
    for name,(a,b) in segments.items():
        e=fit_edges(gray,sat,a,b,scale,min_length=30)
        if local_contrast:
            if e is not None:e['method']='V1'
            else:
                from pickvar.line_edges_local import fit_edges_local
                e=fit_edges_local(gray,sat,a,b,scale,min_length=30)
                if e is not None:e['method']='V2'
        if e is None:out[name]=None;reasons[name]="insufficient_paint";continue
        if not edges.get(name):out[name]=None;reasons[name]="missing_service_edge";continue
        old=edges[name]["negative_edge"]["line"]
        p,q=e["negative_edge"]["endpoints"]
        # Check join and orientation. The old line is used only as a consistency
        # check, not as an unmeasured kitchen boundary.
        join=p if name=="left" else q
        far=q if name=="left" else p
        if abs(distance(old,join))>3*scale or abs(distance(old,far))>5*scale:
            out[name]=None;reasons[name]="inconsistent_with_service_edge";continue
        mid=h.court_to_image([[COURT_W/2,(NVZ_Y0+NET_Y)/2]])[0]
        if distance(e["negative_edge"]["line"],mid)<=0:
            out[name]=None;reasons[name]="wrong_orientation";continue
        out[name]=e;reasons[name]="ok"
    return out,reasons


def extended_geometry(edges,kitchen,net,point,band,scale):
    base=geometry_v1(edges,point,band)
    if base["geometric_status"]!="UNKNOWN" or base["reason"]!="near_kitchen_or_beyond_measured_scope":
        return dict(base,scope="service_v1")
    p=np.asarray(point,float)
    if net is None:return dict(base,reason="net_reference_unavailable",scope="near_kitchen")
    net_distance=distance(net,p)
    result=dict(scope="near_kitchen",net_reference_distance_px=round(net_distance,3),
                review_band_px=band,net_guard_px=max(10*scale,2*band),
                geometric_status="UNKNOWN")
    # Net position is projected, not directly verified. Leave a guard area
    # on the near side; never classify far-half points.
    if net_distance<=result["net_guard_px"]:
        return dict(result,reason="near_net_or_far_scope")
    if not all(kitchen.get(k) for k in ("left","right")):
        return dict(result,reason="missing_direct_kitchen_sideline")
    local={k:kitchen[k]["negative_edge"] for k in ("left","right")}
    local["baseline"]=edges["baseline"]["negative_edge"]
    d={k:distance(v["line"],p) for k,v in local.items()}
    closest=min(d,key=d.get);margin=d[closest]
    result.update(signed_edge_distances_px={k:round(v,3) for k,v in d.items()},
                  nearest_limit_edge=closest,signed_margin_px=round(margin,3))
    if closest in ("left","right"):
        a,b=np.asarray(local[closest]["endpoints"],float)
        v=b-a;along=float((p-a)@v/(v@v))
        result["nearest_edge_fraction"]=round(along,3)
        if not -.12<=along<=1.12:return dict(result,reason="kitchen_edge_extension_not_supported")
    else:
        a,b=np.asarray(local["baseline"]["endpoints"],float)
        v=b-a;along=float((p-a)@v/(v@v))
        if not -.12<=along<=1.12:return dict(result,reason="baseline_extension_not_supported")
    state="IN" if margin>band else "OUT" if margin< -band else "CLOSE"
    return dict(result,geometric_status=state,reason="direct_kitchen_edge_proxy_geometry_only")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--edges",required=True,type=Path)
    p.add_argument("--previous",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--view",action="store_true")
    a=p.parse_args()
    report=json.loads(a.report.read_text());edge_report=json.loads(a.edges.read_text())
    previous=json.loads(a.previous.read_text());run=report["pipeline"]["unfiltered"];meta=run["meta"]
    proxies={int(r["frame"]):r for r in run["contact_proxy"]["rows"]}
    old={int(r["frame"]):r for r in previous["rows"]}
    if set(proxies)!=set(old):raise SystemExit("V1 frames differ from report")
    scale=max(meta["width"],meta["height"])/1280.;band=5*scale
    snaps={int(k):v for k,v in run["near_paint"]["snapshots"].items()}
    marked={int(f) for f in edge_report.get("marked_bad",[])}
    cap=cv2.VideoCapture(report["video"])
    if not cap.isOpened():raise SystemExit("Cannot open video")
    rows=[];counts=Counter();comparison=Counter();marks=[];show=a.view
    try:
        for f in range(max(proxies)+1):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            if f not in proxies:continue
            if image.shape[:2]!=(meta["height"],meta["width"]):raise RuntimeError("Dimensions differ")
            proxy=proxies[f];v1=old[f];cached=edge_report["frames"].get(str(f),{})
            if cached.get("contact")!=proxy or v1.get("contact")!=proxy.get("contact_image_xy"):
                raise SystemExit(f"Report mismatch at frame {f}")
            row=dict(frame=f,source=v1["source"],v1_geometry=v1["geometric_status"],
                     contact=proxy.get("contact_image_xy"),manual_floor_click=v1.get("manual_floor_click"),
                     matched_manual_bounce=v1.get("matched_manual_bounce"),verdict="UNKNOWN",review_only=True)
            edges=cached.get("edges",{});extra={};net=None
            k=cached.get("snapshot_frame");snap=snaps.get(k,{})
            valid=(f not in marked and cached.get("status")=="measured_edges" and
                   snap.get("state")=="REFINED" and snap.get("projection") is not None and
                   snap.get("scene_id")==cached.get("scene_id") and
                   k is not None and 0<=f-k<=max(1,round(meta["fps"]*.25)) and
                   proxy.get("status")=="proxy" and proxy.get("contact_image_xy") is not None)
            if valid:
                h=CourtHomography(snap["projection"]["H"]);net=net_reference(h)
                extra,reasons=measure(image,h,edges,scale)
                row["kitchen_edges"]=extra;row["edge_measurement"]=reasons
                if v1["geometric_status"]!="UNKNOWN":
                    primary={k:v for k,v in v1.items() if k not in row}
                    primary["scope"]="service_v1"
                else:primary=extended_geometry(edges,extra,net,row["contact"],band,scale)
                row.update(primary)
                if row["manual_floor_click"] is not None:
                    ref=extended_geometry(edges,extra,net,row["manual_floor_click"],band,scale)
                    row["manual_click_geometry"]=ref
                    comparison[(row["geometric_status"],ref["geometric_status"])]+=1
            else:row.update(geometric_status="UNKNOWN",reason=v1["reason"],scope="unavailable")
            row["verdict"]="UNKNOWN";row["review_only"]=True
            rows.append(row);counts[row["geometric_status"]]+=1
            print("Frame",f,"| V1:",v1["geometric_status"],"| V2:",row["geometric_status"],
                  "| kitchen edges:",row.get("edge_measurement"),"| net distance:",row.get("net_reference_distance_px"),
                  "| margin:",row.get("signed_margin_px"),"|",row["reason"],"| final: UNKNOWN",flush=True)
            if not show:continue
            vis=image.copy()
            for group in (edges,extra):
                for name,e in group.items():
                    if not e:continue
                    for side,color in (("negative_edge",(0,220,255)),("positive_edge",(255,80,200))):
                        pts=np.rint(e[side]["endpoints"]).astype(int)
                        cv2.line(vis,tuple(pts[0]),tuple(pts[1]),color,1,cv2.LINE_AA)
            if valid:
                pts=np.rint(h.court_to_image([[0,NET_Y],[COURT_W,NET_Y]])).astype(int)
                cv2.line(vis,tuple(pts[0]),tuple(pts[1]),(160,160,160),1,cv2.LINE_AA)
            if row["contact"] is not None:
                cv2.drawMarker(vis,tuple(np.rint(row["contact"]).astype(int)),(0,255,0),cv2.MARKER_CROSS,13,1)
            text=f"Frame {f} | V1 {v1['geometric_status']} -> V2 {row['geometric_status']} | D next / L mark / Q close"
            cv2.putText(vis,text,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(vis,text,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            cv2.namedWindow("Near kitchen audit",cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Near kitchen audit",1200,680);cv2.imshow("Near kitchen audit",vis)
            while True:
                key=cv2.waitKey(0)&255
                if key in (27,ord("q")) or cv2.getWindowProperty("Near kitchen audit",cv2.WND_PROP_VISIBLE)<1:
                    show=False;cv2.destroyAllWindows();break
                if key==ord("l"):marks.append(f);break
                if key in (ord("d"),32):break
    finally:
        cap.release()
        if a.view:cv2.destroyAllWindows()
    out=dict(rows=rows,geometry_counts=dict(counts),
             manual_click_comparison={f"{k[0]} -> {k[1]}":v for k,v in comparison.items()},
             official_verdict_counts={"UNKNOWN":len(rows)},marked_bad=marks,
             note="Development geometry only. Projected net guard and pixel bands are not calibrated uncertainty. No far-half claims, ground confirmation or official IN/OUT.")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
    print("V2 geometric proposals:",dict(counts))
    print("Proxy -> manual click geometry:",out["manual_click_comparison"])
    print("Official verdicts:",out["official_verdict_counts"])
    print("Marked bad:",marks);print(out["note"]);print("Saved:",a.output)

if __name__=="__main__":main()
