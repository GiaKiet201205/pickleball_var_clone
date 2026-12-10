"""Audit both painted edges of near service-box lines using cached geometry.
No inference, no calibration changes, no automatic IN/OUT.
"""
import argparse
import bisect
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.court import CourtHomography,COURT_W,NVZ_Y0


from pickvar.paint_geometry import crossing,fit_edges,audit_frame


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--view",action="store_true",help="Inspect candidate frames, one at a time")
    p.add_argument("--local-contrast",action="store_true",help="Try local contrast V2 for lines rejected by V1")
    a=p.parse_args()
    report=json.loads(a.report.read_text());run=report["pipeline"]["unfiltered"];meta=run["meta"]
    snaps={int(k):v for k,v in run["near_paint"]["snapshots"].items()}
    keys=sorted(snaps)
    events={int(r["frame"]):r for r in run["contact_proxy"]["rows"]}
    wanted={k for k in keys if snaps[k]["state"]=="REFINED"}|set(events)
    spans=meta["analysis_spans"];fps=meta["fps"]
    if not wanted:raise SystemExit("No paint snapshots or contacts")
    cap=cv2.VideoCapture(report["video"])
    if not cap.isOpened():raise SystemExit("Cannot open source video")
    results={};stats=Counter();marks=[];show=a.view
    try:
        for f in range(max(wanted)+1):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            if f not in wanted:continue
            if image.shape[:2]!=(meta["height"],meta["width"]):raise RuntimeError("Video dimensions mismatch")
            i=bisect.bisect_right(keys,f)-1;k=keys[i] if i>=0 else None
            snap=snaps.get(k,{})
            span=next((s for s in spans if s["start"]<=f<=s["end"]),None)
            valid=(k is not None and snap.get("state")=="REFINED" and snap.get("projection") is not None
                   and span is not None and span["start"]<=k and snap["scene_id"]==span["scene_id"]
                   and f-k<=max(1,round(fps*.25)))
            edges=audit_frame(image,snap["projection"],a.local_contrast) if valid else {}
            row=dict(frame=f,snapshot_frame=k,scene_id=span["scene_id"] if span else None,
                     status="measured_edges" if valid else "geometry_unavailable",edges=edges,
                     contact=events.get(f),review_only=True,verdict="UNKNOWN")
            results[f]=row
            if f==k and valid:
                stats["refreshes"]+=1
                for name,e in edges.items():stats[name+"_ok" if e else name+"_failed"]+=1
                stats["all_four_ok"]+=int(all(edges.values()))
                if a.local_contrast:
                    for name,e in edges.items():
                        if e:stats[name+"_method_"+e["method"].lower()]+=1
            if f not in events:continue
            print("Frame",f,"|",row["status"],"| widths px:",
                  {name:e["width_median_px"] if e else None for name,e in edges.items()},flush=True)
            if a.local_contrast:print("  Methods:",{name:e["method"] if e else None for name,e in edges.items()},flush=True)
            if not show:continue
            vis=image.copy()
            for name,e in edges.items():
                if e is None:continue
                for side,color in (("negative_edge",(0,220,255)),("positive_edge",(255,80,200))):
                    points=np.rint(e[side]["endpoints"]).astype(int)
                    cv2.line(vis,tuple(points[0]),tuple(points[1]),color,1,cv2.LINE_AA)
            xy=events[f].get("contact_image_xy")
            if xy is not None:cv2.drawMarker(vis,tuple(np.rint(xy).astype(int)),(0,255,0),cv2.MARKER_CROSS,13,1)
            label=f"Frame {f} | yellow: negative | pink: positive | green: proxy | D next / L mark / Q close"
            cv2.putText(vis,label,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(vis,label,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            cv2.namedWindow("Paint edge audit",cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Paint edge audit",1200,680);cv2.imshow("Paint edge audit",vis)
            while True:
                key=cv2.waitKey(0)&255
                if key in (27,ord("q")) or cv2.getWindowProperty("Paint edge audit",cv2.WND_PROP_VISIBLE)<1:
                    show=False;cv2.destroyAllWindows();break
                if key==ord("l"):marks.append(f);break
                if key in (ord("d"),32):break
    finally:
        cap.release()
        if a.view:cv2.destroyAllWindows()
    print("Refresh summary:",dict(stats))
    print("Candidate frames with all four edges:",sum(all(results[f]["edges"].values()) and bool(results[f]["edges"]) for f in events),"/",len(events))
    print("Marked bad:",marks)
    out=dict(summary=dict(stats),frames=results,marked_bad=marks,edge_mode="hybrid_local" if a.local_contrast else "v1",
             note="Negative edge is exterior to near service box; kitchen is not an outer court boundary. Side lines only measured baseline-to-kitchen, not extended through NVZ. Half-contrast paint edge estimates are review-only; no IN/OUT.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,indent=2))
    print(out["note"]);print("Saved:",a.output)

if __name__=="__main__":main()
