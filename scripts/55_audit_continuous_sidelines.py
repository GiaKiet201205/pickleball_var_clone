"""V3: continuous near sidelines, direct paint when visible, inferred when hidden.
Read cached V2 edge observations. Review geometry only; no official calls.
"""
import argparse
import json
from pathlib import Path
from collections import Counter
from importlib import import_module
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.court import CourtHomography,COURT_W,NVZ_Y0,NET_Y
v2=import_module("54_audit_near_kitchen_geometry")
v1=import_module("53_audit_boundary_geometry")


def classify(edges,kitchen,net,p,band,scale):
    base=v1.geometry(edges,p,band)
    if base["geometric_status"]!="UNKNOWN" or base["reason"]!="near_kitchen_or_beyond_measured_scope":
        return dict(base,scope="service_v1")
    p=np.asarray(p,float)
    out=dict(scope="near_kitchen",geometric_status="UNKNOWN",review_band_px=band)
    if net is None:return dict(out,reason="net_reference_unavailable")
    net_d=v2.distance(net,p)
    guard=max(10*scale,2*band)
    out.update(net_reference_distance_px=round(net_d,3),net_guard_px=guard)
    if net_d<=guard:return dict(out,reason="near_net_or_far_scope")
    # Scope is bounded by the kitchen and projected net cross-sections;
    # an interior point need not have a perpendicular foot on a short
    # sideline segment. Use half-planes rather than segment projection.
    bounds={};sources={};distances={}
    for name in ("left","right","baseline"):
        service=v2.distance(edges[name]["negative_edge"]["line"],p)
        if not np.isfinite(service):return dict(out,reason="invalid_distance")
        if name=="baseline":
            bounds[name]=[service-band,service+band]
            sources[name]="direct_service"
        elif kitchen.get(name) is not None:
            direct=v2.distance(kitchen[name]["negative_edge"]["line"],p)
            if not np.isfinite(direct):return dict(out,reason="invalid_distance")
            bounds[name]=[min(service,direct)-band,max(service,direct)+band]
            sources[name]="direct_kitchen_and_service"
            distances[name+"_direct"]=round(direct,3)
        else:
            # A hidden sideline may be drawn as a continuation. Its signed
            # distance is a weaker estimate; use a larger illustrative band.
            bounds[name]=[service-2*band,service+2*band]
            sources[name]="inferred_service_extension"
        distances[name]=round(service,3)
    low=min(v[0] for v in bounds.values())
    high=min(v[1] for v in bounds.values())
    inferred=any(v=="inferred_service_extension" for v in sources.values())
    state="IN" if low>0 else "OUT" if high<0 else "CLOSE"
    # Missing direct evidence must not create an OUT result from an
    # extrapolated boundary. Clearly interior geometry is still a proposal.
    if inferred and state=="OUT":state="UNKNOWN"
    reason="inferred_sideline_review_only" if inferred else "continuous_sidelines_review_only"
    return dict(out,geometric_status=state,reason=reason,edge_sources=sources,
                signed_service_distances_px=distances,
                illustrative_margin_interval_px=[round(low,3),round(high,3)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--edges",required=True,type=Path)
    p.add_argument("--previous",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    report=json.loads(a.report.read_text());run=report["pipeline"]["unfiltered"];meta=run["meta"]
    edge_report=json.loads(a.edges.read_text());previous=json.loads(a.previous.read_text())
    proxies={int(r["frame"]):r for r in run["contact_proxy"]["rows"]}
    prior={int(r["frame"]):r for r in previous["rows"]}
    if set(prior)!=set(proxies):raise SystemExit("V2 and report candidate mismatch")
    snaps={int(k):v for k,v in run["near_paint"]["snapshots"].items()}
    bad={int(f) for f in edge_report.get("marked_bad",[])}|{int(f) for f in previous.get("marked_bad",[])}
    scale=max(meta["width"],meta["height"])/1280.;band=5*scale
    rows=[];counts=Counter();comparisons=Counter()
    for f,proxy in sorted(proxies.items()):
        old=prior[f];cached=edge_report["frames"].get(str(f),{})
        if cached.get("contact")!=proxy or old.get("contact")!=proxy.get("contact_image_xy"):
            raise SystemExit(f"Report mismatch at frame {f}")
        row=dict(frame=f,v2_geometry=old["geometric_status"],contact=proxy.get("contact_image_xy"),
                 manual_floor_click=old.get("manual_floor_click"),matched_manual_bounce=old.get("matched_manual_bounce"),
                 verdict="UNKNOWN",ground_contact="unconfirmed",review_only=True)
        k=cached.get("snapshot_frame");snap=snaps.get(k,{})
        valid=(f not in bad and cached.get("status")=="measured_edges" and snap.get("state")=="REFINED"
               and snap.get("projection") is not None and k is not None
               and snap.get("scene_id")==cached.get("scene_id")
               and 0<=f-k<=max(1,round(meta["fps"]*.25))
               and proxy.get("status")=="proxy" and row["contact"] is not None)
        if valid:
            h=CourtHomography(snap["projection"]["H"]);net=v2.net_reference(h)
            edges=cached["edges"];kitchen=old.get("kitchen_edges",{})
            row.update(classify(edges,kitchen,net,row["contact"],band,scale))
            if row["manual_floor_click"] is not None:
                ref=classify(edges,kitchen,net,row["manual_floor_click"],band,scale)
                row["manual_click_geometry"]=ref
                comparisons[(row["geometric_status"],ref["geometric_status"])]+=1
        else:row.update(geometric_status="UNKNOWN",reason="visually_marked_bad" if f in bad else "geometry_unavailable")
        rows.append(row);counts[row["geometric_status"]]+=1
        print("Frame",f,"| V2:",old["geometric_status"],"| V3:",row["geometric_status"],
              "| net distance:",row.get("net_reference_distance_px"),
              "| interval px:",row.get("illustrative_margin_interval_px"),
              "| sources:",row.get("edge_sources"),
              "| reason:",row["reason"],"| manual:",row.get("manual_click_geometry",{}).get("geometric_status"),
              "| final: UNKNOWN")
    out=dict(rows=rows,geometry_counts=dict(counts),manual_click_comparison={f"{k[0]} -> {k[1]}":v for k,v in comparisons.items()},
             official_verdict_counts={"UNKNOWN":len(rows)},
             note="Continuous sidelines are physical straight-line assumptions. Bands and projected net scope are uncalibrated. Inferred geometry and contact proxies remain review-only.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,indent=2))
    print("V3 geometric proposals:",dict(counts))
    print("Proxy -> manual click geometry:",out["manual_click_comparison"])
    print("Official verdicts:",out["official_verdict_counts"])
    print(out["note"]);print("Saved:",a.output)

if __name__=="__main__":main()
