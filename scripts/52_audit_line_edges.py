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


def crossing(x0,x1,y0,y1,threshold):
    if abs(y1-y0)<1e-6:return (x0+x1)/2
    return x0+(x1-x0)*float(np.clip((threshold-y0)/(y1-y0),0,1))


def fit_edges(gray,sat,a,b,scale,min_length=60):
    a,b=np.asarray(a,float),np.asarray(b,float)
    length=float(np.linalg.norm(b-a))
    if not np.isfinite(length) or length<max(24.,min_length*scale):return None
    normal=np.array([-(b-a)[1],(b-a)[0]])/length
    radius=max(9,round(11*scale))
    offsets=np.arange(-radius,radius+.25,.5,dtype=np.float32)
    fractions=np.linspace(.10,.90,80)
    grid=(a+fractions[:,None]*(b-a))[:,None,:]+offsets[None,:,None]*normal
    x,y=grid[:,:,0].astype(np.float32),grid[:,:,1].astype(np.float32)
    if x.min()<1 or y.min()<1 or x.max()>=gray.shape[1]-1 or y.max()>=gray.shape[0]-1:return None
    lum=cv2.remap(gray,x,y,cv2.INTER_LINEAR)
    chroma=cv2.remap(sat,x,y,cv2.INTER_LINEAR)
    rows=[]
    for i,row in enumerate(lum):
        # Near the known paint centre, require a white, bright peak with
        # independently darker flanks. Edge = local half-contrast crossing.
        valid=np.flatnonzero((row>=125)&(chroma[i]<=100)&(np.abs(offsets)<=max(3,4*scale)))
        if not len(valid):continue
        k=int(max(valid,key=lambda j:float(row[j])-3*abs(float(offsets[j]))))
        l=k;r=k
        while l>0 and row[l-1]>=125 and chroma[i,l-1]<=100:l-=1
        while r<len(row)-1 and row[r+1]>=125 and chroma[i,r+1]<=100:r+=1
        n=max(3,round(4*scale/.5))
        if l<n or r+n>=len(row):continue
        left_bg=float(np.median(row[l-n:l]));right_bg=float(np.median(row[r+1:r+1+n]))
        peak=float(np.percentile(row[l:r+1],80))
        if min(peak-left_bg,peak-right_bg)<20:continue
        tl=(peak+left_bg)/2;tr=(peak+right_bg)/2
        il=k;ir=k
        while il>0 and row[il]>=tl:il-=1
        while ir<len(row)-1 and row[ir]>=tr:ir+=1
        if il==0 or ir==len(row)-1 or il==k or ir==k:continue
        low=crossing(offsets[il],offsets[il+1],row[il],row[il+1],tl)
        high=crossing(offsets[ir-1],offsets[ir],row[ir-1],row[ir],tr)
        width=high-low
        if not max(.8,scale*.7)<=width<=max(8,12*scale):continue
        if abs((low+high)/2)>max(3,4*scale):continue
        rows.append((fractions[i]*length,float(low),float(high)))
    if len(rows)<30:return None
    arr=np.asarray(rows);t=arr[:,0]/length
    # Paired robust regression: both edges must be supported at the same
    # positions, across the segment, not only one short unoccluded patch.
    tol=max(.85,1.25*scale)
    best=None
    for i in range(0,len(t),3):
        for j in range(i+1,len(t),3):
            if t[j]-t[i]<.35:continue
            slopes=(arr[j,1:]-arr[i,1:])/(t[j]-t[i])
            intercept=arr[i,1:]-slopes*t[i]
            good=np.max(np.abs(arr[:,1:]-(t[:,None]*slopes+intercept)),axis=1)<=tol
            if best is None or good.sum()>best.sum():best=good
    if best is None or best.sum()<max(26,.55*len(t)):return None
    q=arr[best];u=q[:,0]/length
    if np.ptp(u)<.55 or len(set((u*4).astype(int)))<3:return None
    fit=np.polyfit(u,q[:,1:],1)
    errs=q[:,1:]-(u[:,None]*fit[0]+fit[1])
    rms=float(np.sqrt(np.mean(errs**2)))
    ends=np.array([fit[1],fit[0]+fit[1]])
    widths=ends[:,1]-ends[:,0]
    if rms>tol or min(widths)<.6 or max(widths)>max(8,12*scale):return None
    if max(abs(ends.flatten()))>=radius-1:return None
    def edge(which):
        p=a+normal*ends[0,which];q=b+normal*ends[1,which]
        line=np.cross(np.r_[p,1.],np.r_[q,1.]);line/=np.linalg.norm(line[:2])
        # Sign points toward service-box interior (positive).
        if np.dot(line[:2],normal)<0:line=-line
        return dict(endpoints=[p.tolist(),q.tolist()],line=line.tolist())
    return dict(negative_edge=edge(0),positive_edge=edge(1),samples=int(best.sum()),
                width_median_px=round(float(np.median(q[:,2]-q[:,1])),3),
                width_endpoints_px=widths.tolist(),fit_rms_px=round(rms,3),
                center_shift_px=round(float(np.mean(ends)),3),
                sampled_fraction=[float(u.min()),float(u.max())])


def audit_frame(image,projection,local_contrast=False):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[:,:,1]
    scale=max(image.shape[:2])/1280.
    h=CourtHomography(projection["H"])
    corners=h.court_to_image([[0,NVZ_Y0],[COURT_W,NVZ_Y0],[COURT_W,0],[0,0]])
    result={}
    for i,name in enumerate(("kitchen","right","baseline","left")):
        result[name]=fit_edges(gray,sat,corners[i],corners[(i+1)%4],scale)
        if result[name] is not None:
            if local_contrast:result[name]["method"]="V1"
        elif local_contrast:
            from pickvar.line_edges_local import fit_edges_local
            result[name]=fit_edges_local(gray,sat,corners[i],corners[(i+1)%4],scale)
            if result[name] is not None:result[name]["method"]="V2"
    return result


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
