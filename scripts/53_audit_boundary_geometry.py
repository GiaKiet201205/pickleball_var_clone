"""Review-only signed distances from contact proxies to measured paint edges.
Near service-box region only. Never output an official IN/OUT decision.
No video decoding, inference, training or calibration changes.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

NAMES=("left","right","baseline","kitchen")
OUTER=("left","right","baseline")


def geometry(edges,point,band):
    if not all(edges.get(k) for k in NAMES):
        return dict(geometric_status="UNKNOWN",reason="missing_measured_edges")
    p=np.asarray(point,float)
    if p.shape!=(2,) or not np.isfinite(p).all():
        return dict(geometric_status="UNKNOWN",reason="invalid_point")
    segments={k:np.asarray(edges[k]["negative_edge"]["endpoints"],float) for k in NAMES}
    if any(s.shape!=(2,2) or not np.isfinite(s).all() for s in segments.values()):
        return dict(geometric_status="UNKNOWN",reason="invalid_edges")
    interior=np.mean(np.concatenate(list(segments.values())),axis=0)
    distances={};along={}
    for k,s in segments.items():
        line=np.asarray(edges[k]["negative_edge"]["line"],float)
        if line.shape!=(3,) or not np.isfinite(line).all():
            return dict(geometric_status="UNKNOWN",reason="invalid_edge_line")
        norm=np.linalg.norm(line[:2]);delta=s[1]-s[0];length2=float(delta@delta)
        if norm<1e-8 or length2<1e-8:
            return dict(geometric_status="UNKNOWN",reason="degenerate_edge")
        line=line/norm
        if float(line@np.r_[interior,1.])<=0:
            return dict(geometric_status="UNKNOWN",reason="inconsistent_edge_orientation")
        distances[k]=float(line@np.r_[p,1.])
        along[k]=float((p-s[0])@delta/length2)
    result=dict(signed_edge_distances_px={k:round(v,3) for k,v in distances.items()},
                edge_along_fraction={k:round(v,3) for k,v in along.items()},
                kitchen_scope_only=True,review_band_px=band)
    # Kitchen is not an outer rally boundary. Our side lines end at the
    # kitchen; do not extrapolate them into NVZ or far court.
    if distances["kitchen"]<=band:
        return dict(result,geometric_status="UNKNOWN",reason="near_kitchen_or_beyond_measured_scope")
    closest=min(OUTER,key=lambda k:distances[k])
    margin=distances[closest]
    result.update(nearest_limit_edge=closest,signed_margin_px=round(margin,3))
    # Refuse distant extrapolation of the most relevant measured segment.
    if not -.12<=along[closest]<=1.12:
        return dict(result,geometric_status="UNKNOWN",reason="edge_extension_not_supported")
    state="IN" if margin>band else "OUT" if margin< -band else "CLOSE"
    return dict(result,geometric_status=state,reason="proxy_geometry_only")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--edges",required=True,type=Path)
    p.add_argument("--audit",required=True,type=Path,help="Existing manual floor-click audit, for comparison only")
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    report=json.loads(a.report.read_text());edge_report=json.loads(a.edges.read_text())
    audit=json.loads(a.audit.read_text());run=report["pipeline"]["unfiltered"]
    meta=run["meta"];scale=max(meta["width"],meta["height"])/1280.
    bands=[3*scale,5*scale,8*scale]
    rows=[];bad={int(f) for f in edge_report.get("marked_bad",[])}
    labels={int(r["candidate_frame"]):r for r in audit["rows"]}
    retained={int(e["frame"]):e for e in run["bounce_v81"]["retained"]}
    proxies=run["contact_proxy"]["rows"]
    counts=Counter();manual_counts=Counter()
    for proxy in proxies:
        f=int(proxy["frame"]);e=retained[f]
        cached=edge_report["frames"].get(str(f),{})
        if cached.get("contact")!=proxy:
            raise SystemExit(f"Edge report contact mismatch at frame {f}")
        label=labels.get(f,{})
        if label and (label.get("source")!=e.get("source") or label.get("candidate_image_xy")!=e.get("image_xy")):
            raise SystemExit(f"Manual audit candidate mismatch at frame {f}")
        row=dict(frame=f,source=e["source"],contact=proxy.get("contact_image_xy"),
                 manual_floor_click=label.get("manual_floor_click"),
                 matched_manual_bounce=bool(label),review_only=True,
                 ground_contact="unconfirmed",verdict="UNKNOWN")
        if f in bad:
            primary=dict(geometric_status="UNKNOWN",reason="visually_marked_bad_edges")
        elif cached.get("status")!="measured_edges":
            primary=dict(geometric_status="UNKNOWN",reason="geometry_unavailable")
        elif proxy.get("status")!="proxy" or proxy.get("contact_image_xy") is None:
            primary=dict(geometric_status="UNKNOWN",reason="contact_proxy_unavailable")
        else:
            primary=geometry(cached["edges"],proxy["contact_image_xy"],bands[1])
            row["sensitivity"]={str(round(b,3)):geometry(cached["edges"],proxy["contact_image_xy"],b)["geometric_status"] for b in bands}
            if row["manual_floor_click"] is not None:
                ref=geometry(cached["edges"],row["manual_floor_click"],bands[1])
                row["manual_click_geometry"]=ref
                manual_counts[(primary["geometric_status"],ref["geometric_status"])]+=1
        row.update(primary);rows.append(row);counts[row["geometric_status"]]+=1
        print("Frame",f,"| geometry:",row["geometric_status"],"| margin px:",row.get("signed_margin_px"),
              "| edge:",row.get("nearest_limit_edge"),"|",row["reason"],
              "| manual:",row.get("manual_click_geometry",{}).get("geometric_status"),
              "| final: UNKNOWN")
    comparison={f"{a} -> {b}":v for (a,b),v in manual_counts.items()}
    out=dict(rows=rows,geometry_counts=dict(counts),manual_click_comparison=comparison,
             official_verdict_counts={"UNKNOWN":len(rows)},bands_px=bands,
             note="Bands are illustrative development thresholds, not calibrated uncertainty bounds. Signed distances are image-plane pixels. Kitchen is scope only. No ground proof or official IN/OUT.")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
    print("Geometric proposals:",dict(counts))
    print("Proxy -> manual click geometry:",comparison)
    print("Official verdicts:",out["official_verdict_counts"])
    print(out["note"]);print("Saved:",a.output)

if __name__=="__main__":main()
