"""Diagnose kitchen paint fitting failures with independent parameter variants.
Read representative refresh frames, replay the existing court gate only.
All alternate fits are diagnostic, not accepted calibration.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.config import load_config
from pickvar.court import CourtHomography,COURT_W,NVZ_Y0
from pickvar.primary_view import PrimaryViewGate
from pickvar.near_court import NearCourtTracker

VARIANTS={
    "v1":(13,125,100,12,.045),
    "wider_search":(35,125,100,12,.10),
    "wider_paint":(13,125,100,24,.045),
    "relaxed_color":(13,95,150,12,.045),
    "combined":(35,95,150,24,.10),
}


def probe(gray,sat,a,b,scale,settings):
    radius0,lum_min,sat_max,width_max,slope_max=settings
    a,b=np.asarray(a,float),np.asarray(b,float)
    length=float(np.linalg.norm(b-a))
    if length<60*scale:return dict(status="short_segment")
    normal=np.array([-(b-a)[1],(b-a)[0]])/length
    radius=max(7,round(radius0*scale))
    fractions=np.linspace(.09,.91,80)
    offsets=np.arange(-radius,radius+1,dtype=np.float32)
    grid=(a+fractions[:,None]*(b-a))[:,None,:]+offsets[None,:,None]*normal
    x,y=grid[:,:,0].astype(np.float32),grid[:,:,1].astype(np.float32)
    if x.min()<1 or y.min()<1 or x.max()>=gray.shape[1]-1 or y.max()>=gray.shape[0]-1:
        return dict(status="search_outside_image")
    lum=cv2.remap(gray,x,y,cv2.INTER_LINEAR)
    saturation=cv2.remap(sat,x,y,cv2.INTER_LINEAR)
    pts=[];rejected=Counter()
    for i,row in enumerate(lum):
        indices=np.flatnonzero((row>=lum_min)&(saturation[i]<=sat_max))
        if not len(indices):rejected["no_white_pixels"]+=1;continue
        options=[]
        for g in np.split(indices,np.where(np.diff(indices)>1)[0]+1):
            if len(g)>max(3,round(width_max*scale)):
                rejected["too_wide"]+=1;continue
            if g[0]==0 or g[-1]==len(row)-1:
                rejected["touches_search_boundary"]+=1;continue
            n=max(2,round(4*scale))
            flank=np.r_[row[max(0,g[0]-n):g[0]],row[g[-1]+1:g[-1]+1+n]]
            if len(flank)<2:continue
            contrast=float(np.mean(row[g])-np.median(flank))
            if contrast<15:rejected["low_contrast"]+=1;continue
            center=float((offsets[g[0]]+offsets[g[-1]])/2)
            options.append((contrast-.9*abs(center),center,len(g),contrast))
        if options:
            _,center,width,contrast=max(options)
            pts.append((fractions[i]*length,center,width,contrast))
    result=dict(status="too_few_samples",samples=len(pts),rejects=dict(rejected))
    if len(pts)<30:return result
    pts=np.asarray(pts);tol=max(1.5,2*scale);best=None
    for i in range(0,len(pts),3):
        for j in range(i+1,len(pts),3):
            dx=pts[j,0]-pts[i,0]
            if dx<.35*length:continue
            slope=(pts[j,1]-pts[i,1])/dx
            if abs(slope)>slope_max:continue
            good=np.abs(pts[:,1]-(slope*(pts[:,0]-pts[i,0])+pts[i,1]))<=tol
            if best is None or good.sum()>best.sum():best=good
    if best is None:return dict(result,status="no_consensus")
    good=pts[best];result.update(inliers=len(good),spread=round(float(np.ptp(good[:,0])/length),3))
    if len(good)<max(26,.55*len(pts)) or np.ptp(good[:,0])<.55*length:
        return dict(result,status="insufficient_consensus")
    if len(set((good[:,0]/length*4).astype(int)))<3:
        return dict(result,status="poor_coverage")
    slope,intercept=np.polyfit(good[:,0],good[:,1],1)
    rms=float(np.sqrt(np.mean((good[:,1]-slope*good[:,0]-intercept)**2)))
    result.update(rms_px=round(rms,3),offset_px=[round(float(intercept),2),round(float(slope*length+intercept),2)],
                  median_width_px=round(float(np.median(good[:,2])),2),
                  median_contrast=round(float(np.median(good[:,3])),2))
    if rms>tol or max(abs(intercept),abs(slope*length+intercept))>radius*.9:
        return dict(result,status="fit_outside_limits")
    p=a+normal*intercept;q=b+normal*(slope*length+intercept)
    return dict(result,status="ok",endpoints=[p.tolist(),q.tolist()])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--count",type=int,default=8)
    p.add_argument("--view",action="store_true")
    a=p.parse_args()
    report=json.loads(a.report.read_text());run=report["pipeline"]["unfiltered"];meta=run["meta"]
    candidates=sorted(int(k) for k,v in run["near_paint"]["snapshots"].items()
                      if v.get("state") in ("REFINED","FALLBACK") and v.get("detail"))
    if not candidates or a.count<1:raise SystemExit("No recorded paint refreshes or invalid count")
    n=min(a.count,len(candidates))
    wanted={candidates[(2*i+1)*len(candidates)//(2*n)] for i in range(n)}
    cap=cv2.VideoCapture(report["video"])
    if not cap.isOpened():raise SystemExit("Cannot open video")
    fps=float(meta["fps"]);scale=max(meta["width"],meta["height"])/1280.
    cfg=load_config()["analyze"]
    gate=PrimaryViewGate(fps,"side")
    near=NearCourtTracker(fps,view="side",full_court=cfg.get("side_court_scope","near")=="full",stabilize=True)
    near.interval=gate.interval
    rows=[];summary=Counter();marked=[];show=a.view
    try:
        for f in range(max(wanted)+1):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            if image.shape[:2]!=(meta["height"],meta["width"]):raise RuntimeError("Dimensions mismatch")
            accepted=gate.update(f,image)
            if gate.changed:near.reset_geometry()
            if not accepted:near.current=None;projection=None
            elif gate.last_check==f:projection,_=near.update(f,image,detected=gate.detected)
            else:projection,_=near.update(f,image)
            near.history.clear()
            if f not in wanted:continue
            if projection is None:
                print("Frame",f,"no replay geometry",flush=True)
                rows.append(dict(frame=f,status="no_replay_geometry"));continue
            h=CourtHomography(projection["H"])
            corners=h.court_to_image([[0,NVZ_Y0],[COURT_W,NVZ_Y0],[COURT_W,0],[0,0]])
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
            sat=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[:,:,1]
            tests={name:probe(gray,sat,corners[0],corners[1],scale,v) for name,v in VARIANTS.items()}
            rows.append(dict(frame=f,projected_kitchen=corners[:2].tolist(),tests=tests))
            print("Frame",f,flush=True)
            for name,r in tests.items():
                summary[(name,r["status"])]+=1
                print(" ",name,r["status"],"samples:",r.get("samples"),"inliers:",r.get("inliers"),
                      "offset:",r.get("offset_px"),"width:",r.get("median_width_px"),
                      "rejects:",r.get("rejects") if name=="v1" else None,flush=True)
            if not show:continue
            vis=image.copy()
            def draw(pts,color):
                pts=np.rint(pts).astype(int)
                cv2.line(vis,tuple(pts[0]),tuple(pts[1]),color,2,cv2.LINE_AA)
            draw(corners[:2],(0,220,255))
            colors={"v1":(0,255,0),"wider_search":(255,180,0),"wider_paint":(255,0,255),
                    "relaxed_color":(0,130,255),"combined":(255,255,255)}
            modes=list(VARIANTS);i=0
            cv2.namedWindow("Kitchen fit diagnosis",cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Kitchen fit diagnosis",1200,680)
            while True:
                mode=modes[i];r=tests[mode];vis=image.copy()
                draw(corners[:2],(0,220,255))
                if r["status"]=="ok":draw(r["endpoints"],colors[mode])
                for j,msg in enumerate([f"Frame {f} | {mode} | {r['status']}",
                                         "Yellow = old kitchen | other = candidate | V switch | L wrong | D next | Q close"]):
                    cv2.putText(vis,msg,(12,25+25*j),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4,cv2.LINE_AA)
                    cv2.putText(vis,msg,(12,25+25*j),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow("Kitchen fit diagnosis",vis);key=cv2.waitKey(0)&255
                if key in (27,ord("q")) or cv2.getWindowProperty("Kitchen fit diagnosis",cv2.WND_PROP_VISIBLE)<1:
                    show=False;cv2.destroyAllWindows();break
                if key==ord("v"):i=(i+1)%len(modes)
                if key==ord("l"):marked.append(dict(frame=f,variant=mode))
                if key in (ord("d"),32):break
    finally:
        cap.release()
        if a.view:cv2.destroyAllWindows()
    out=dict(rows=rows,summary={f"{k[0]}:{k[1]}":v for k,v in summary.items()},marked_wrong=marked,
             note="Diagnostic variants only. Wider or relaxed fits may select wrong paint. No calibration changes.")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2))
    print("Summary:",out["summary"]);print("Marked wrong:",marked);print("Saved:",a.output)

if __name__=="__main__":main()
