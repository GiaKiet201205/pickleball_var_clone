"""Audit same-frame mixed-line recovery on failed Hybrid refreshes only."""
import argparse
import json
import sys
from pathlib import Path
from collections import Counter
from importlib import import_module
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.court import CourtHomography,COURT_W,COURT_L,NVZ_Y0
from pickvar.near_paint import fit_line
draw_near=import_module("59_compare_local_paint").draw_near
NAMES=("kitchen","right","baseline","left")


def recover(frame,base,local_detail):
    if local_detail.get("failed")!="missing_lines":
        return None,dict(failed="not_missing_lines")
    scale=max(frame.shape[:2])/1280.
    target=np.float32([[0,NVZ_Y0],[COURT_W,NVZ_Y0],[COURT_W,0],[0,0]])
    corners=CourtHomography(base["H"]).court_to_image(target)
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)[:,:,1]
    lines=[];stats={};missing=[]
    for i,name in enumerate(NAMES):
        detail=local_detail.get("lines",{}).get(name,{})
        if "endpoints" in detail and "failed" not in detail:
            p,q=np.asarray(detail["endpoints"],float)
            line=np.cross(np.r_[p,1.],np.r_[q,1.])
            line/=np.linalg.norm(line[:2])
            stats[name]=dict(detail,method="V2")
        else:
            # Independently detect the missing stripe with the original
            # stricter V1 search. Never borrow a line from an older frame.
            fit=fit_line(gray,sat,corners[i],corners[(i+1)%4],scale)
            if fit is None:
                missing.append(name)
                stats[name]=dict(method="none",v2_failed=detail.get("failed"))
                lines.append(None);continue
            line,d=fit
            stats[name]=dict(d,method="V1",v2_failed=detail.get("failed"))
        lines.append(line)
    if missing:return None,dict(failed="missing_lines",missing=missing,lines=stats)
    points=[]
    for i in range(4):
        p=np.cross(lines[i-1],lines[i])
        if abs(p[2])<1e-8:return None,dict(failed="intersection",lines=stats)
        points.append(p[:2]/p[2])
    points=np.asarray(points,np.float32)
    old=corners.astype(np.float32)
    if not np.isfinite(points).all() or not cv2.isContourConvex(points):
        return None,dict(failed="convexity",lines=stats)
    area0=cv2.contourArea(old,oriented=True);area=cv2.contourArea(points,oriented=True)
    if abs(area0)<1 or not .8<=area/area0<=1.2:
        return None,dict(failed="area_or_orientation",lines=stats)
    shift=float(np.linalg.norm(points-corners,axis=1).max())
    if shift>2*max(7,round(13*scale)):
        return None,dict(failed="corner_shift",near_shift_px=shift,lines=stats)
    matrix=cv2.getPerspectiveTransform(points,target)
    try:
        full=CourtHomography(matrix).court_to_image([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
    except np.linalg.LinAlgError:return None,dict(failed="singular",lines=stats)
    if not np.isfinite(full).all() or not cv2.isContourConvex(full.astype(np.float32)):
        return None,dict(failed="extrapolation",lines=stats)
    return dict(base,H=matrix.tolist(),corners=full.tolist(),geometry_held=True,
                geometry_verified=False,review_only=True,scope="near",
                boundary_reference="paint_center",source="experimental_mixed_lines"),dict(lines=stats,near_shift_px=round(shift,3))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hybrid",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--view",action="store_true")
    a=p.parse_args()
    if a.hybrid.resolve()==a.output.resolve():p.error("use a new output")
    report=json.loads(a.hybrid.read_text())
    rows=report["refreshes"];wanted={r["frame"]:r for r in rows if r["state"]=="FAILED"}
    results=[];marks=[];show=a.view
    if wanted:
        cap=cv2.VideoCapture(report["video"])
        if not cap.isOpened():raise SystemExit("Cannot open original video")
        try:
            for f in range(max(wanted)+1):
                ok,image=cap.read()
                if not ok:raise RuntimeError(f"Cannot decode {f}")
                if f not in wanted:continue
                row=wanted[f]
                fit,detail=recover(image,row["original"],row.get("v2") or {})
                status="MIXED" if fit is not None else "FAILED"
                results.append(dict(frame=f,state=status,projection=fit,detail=detail))
                print("Frame",f,"|",status,"|",detail.get("failed","ok"),
                      "| sources:",{k:v["method"] for k,v in detail.get("lines",{}).items()},
                      "| missing:",detail.get("missing"),"| shift:",detail.get("near_shift_px"),flush=True)
                if fit is None or not show:continue
                win="Mixed line recovery review"
                cv2.namedWindow(win,cv2.WINDOW_NORMAL);cv2.resizeWindow(win,1200,680)
                mode=0
                while True:
                    vis=image.copy()
                    if mode==0:draw_near(vis,fit,(0,255,0))
                    elif mode==1:draw_near(vis,row["original"],(0,220,255))
                    for j,msg in enumerate([f"Frame {f} | {['MIXED','ORIGINAL','RAW'][mode]}",
                                             "V switch | 1 aligned | L wrong | U unsure | D skip | Q close"]):
                        cv2.putText(vis,msg,(12,25+25*j),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4,cv2.LINE_AA)
                        cv2.putText(vis,msg,(12,25+25*j),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                    cv2.imshow(win,vis);k=cv2.waitKey(0)&255
                    if k in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:
                        show=False;cv2.destroyAllWindows();break
                    if k in (ord("v"),ord("V")):mode=(mode+1)%3
                    if k in (ord("d"),ord("D")):break
                    if k in (ord("1"),ord("l"),ord("L"),ord("u"),ord("U")):
                        if mode!=0:
                            print("Switch to MIXED before marking",flush=True);continue
                        label="aligned" if k==ord("1") else "wrong" if k in (ord("l"),ord("L")) else "uncertain"
                        marks.append(dict(frame=f,label=label));break
        finally:cap.release();cv2.destroyAllWindows()
    baseline=Counter(r["state"] for r in rows)
    recovered=sum(r["state"]=="MIXED" for r in results)
    after=dict(baseline);after["FAILED"]=baseline["FAILED"]-recovered;after["MIXED"]=recovered
    out=dict(video=report["video"],baseline_counts=dict(baseline),mixed_counts=after,
             recovery=results,review=marks,review_counts=dict(Counter(r["label"] for r in marks)),
             review_only=True,note="Same-frame stripe proposals; unreviewed fits not verified. Original results unchanged.")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
    print("Baseline:",dict(baseline));print("Mixed:",after)
    print("Review:",marks);print("Review counts:",out["review_counts"])
    print("Saved:",a.output);print(out["note"])

if __name__=="__main__":main()
