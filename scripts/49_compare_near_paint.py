"""Compare baseline court with direct near-half paint fitting; review only."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from importlib import import_module
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from pickvar.court import COURT_W,COURT_L,NVZ_Y0,CourtHomography
from pickvar.primary_view import PrimaryViewGate
from pickvar.near_court import NearCourtTracker
draw=import_module("29_check_side_court").draw

def fit_line(gray,sat,a,b,scale):
    a,b=np.asarray(a,float),np.asarray(b,float)
    length=float(np.linalg.norm(b-a))
    if length<60*scale:return None
    normal=np.array([-(b-a)[1],(b-a)[0]])/length
    radius=max(7,round(13*scale))
    fractions=np.linspace(.09,.91,80)
    offsets=np.arange(-radius,radius+1,dtype=np.float32)
    grid=(a+fractions[:,None]*(b-a))[:,None,:]+offsets[None,:,None]*normal
    x,y=grid[:,:,0].astype(np.float32),grid[:,:,1].astype(np.float32)
    if x.min()<1 or y.min()<1 or x.max()>=gray.shape[1]-1 or y.max()>=gray.shape[0]-1:return None
    lum=cv2.remap(gray,x,y,cv2.INTER_LINEAR)
    saturation=cv2.remap(sat,x,y,cv2.INTER_LINEAR)
    pts=[]
    for i,row in enumerate(lum):
        indices=np.flatnonzero((row>=125)&(saturation[i]<=100))
        if not len(indices):continue
        options=[]
        for g in np.split(indices,np.where(np.diff(indices)>1)[0]+1):
            if not len(g) or len(g)>max(3,round(12*scale)) or g[0]==0 or g[-1]==len(row)-1:continue
            n=max(2,round(4*scale))
            flank=np.r_[row[max(0,g[0]-n):g[0]],row[g[-1]+1:g[-1]+1+n]]
            if len(flank)<2:continue
            contrast=float(np.mean(row[g])-np.median(flank))
            if contrast<15:continue
            center=float((offsets[g[0]]+offsets[g[-1]])/2)
            options.append((contrast-.9*abs(center),center))
        if options:pts.append((fractions[i]*length,max(options)[1]))
    if len(pts)<30:return None
    pts=np.asarray(pts)
    tol=max(1.5,2*scale);best=None
    for i in range(0,len(pts),3):
        for j in range(i+1,len(pts),3):
            dx=pts[j,0]-pts[i,0]
            if dx<.35*length:continue
            slope=(pts[j,1]-pts[i,1])/dx
            if abs(slope)>.045:continue
            good=np.abs(pts[:,1]-(slope*(pts[:,0]-pts[i,0])+pts[i,1]))<=tol
            if best is None or good.sum()>best.sum():best=good
    if best is None:return None
    good=pts[best]
    if len(good)<max(26,.55*len(pts)) or np.ptp(good[:,0])<.55*length:return None
    if len(set((good[:,0]/length*4).astype(int)))<3:return None
    slope,intercept=np.polyfit(good[:,0],good[:,1],1)
    rms=float(np.sqrt(np.mean((good[:,1]-slope*good[:,0]-intercept)**2)))
    if rms>tol or max(abs(intercept),abs(slope*length+intercept))>radius*.9:return None
    p=a+normal*intercept;q=b+normal*(slope*length+intercept)
    line=np.cross(np.r_[p,1.],np.r_[q,1.])
    return line/np.linalg.norm(line[:2]),dict(samples=len(good),rms=round(rms,2))

def refine(frame,projection):
    if projection is None:return None,{"failed":"no_projection"}
    h,w=frame.shape[:2];scale=max(w,h)/1280.
    target=np.float32([[0,NVZ_Y0],[COURT_W,NVZ_Y0],[COURT_W,0],[0,0]])
    old=CourtHomography(projection["H"])
    corners=old.court_to_image(target)
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)[:,:,1]
    lines=[];stats={}
    for i,name in enumerate(("kitchen","right","baseline","left")):
        result=fit_line(gray,sat,corners[i],corners[(i+1)%4],scale)
        if result is None:return None,{"failed":name}
        line,detail=result;lines.append(line);stats[name]=detail
    points=[]
    for i in range(4):
        p=np.cross(lines[i-1],lines[i])
        if abs(p[2])<1e-8:return None,{"failed":"intersection"}
        points.append(p[:2]/p[2])
    points=np.asarray(points,np.float32)
    if not np.isfinite(points).all() or not cv2.isContourConvex(points):return None,{"failed":"convexity"}
    shift=float(np.linalg.norm(points-corners,axis=1).max())
    if shift>2*max(7,round(13*scale)):return None,{"failed":"corner_shift"}
    matrix=cv2.getPerspectiveTransform(points,target)
    try:
        new=CourtHomography(matrix)
        full=new.court_to_image([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
    except np.linalg.LinAlgError:return None,{"failed":"singular"}
    if not np.isfinite(full).all() or not cv2.isContourConvex(full.astype(np.float32)):return None,{"failed":"extrapolation"}
    return dict(projection,H=matrix.tolist(),corners=full.tolist(),geometry_held=True,
                source="experimental_near_paint"),dict(lines=stats,near_shift_px=round(shift,2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",required=True)
    p.add_argument("--max-frames",type=int,default=600)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    cap=cv2.VideoCapture(a.video)
    if not cap.isOpened():raise SystemExit("Cannot open video")
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.
    gate=PrimaryViewGate(fps,"side")
    near=NearCourtTracker(fps,view="side",stabilize=True);near.interval=gate.interval
    window="Near court paint comparison"
    cv2.namedWindow(window,cv2.WINDOW_NORMAL);cv2.resizeWindow(window,1200,680)
    print("V switch original/refined | L mark bad | Space pause/play | D next | Q save")
    counts=Counter();refreshes=[];marks={};f=0;mode="original";paused=False;stop=False
    fitted=None;detail={}
    try:
        while not a.max_frames or f<a.max_frames:
            ok,image=cap.read()
            if not ok:break
            accepted=gate.update(f,image)
            if gate.changed:near.reset_geometry();fitted=None;detail={}
            if not accepted:
                near.current=None;projection=None;fitted=None;detail={}
            else:
                if gate.last_check==f:projection,changed=near.update(f,image,detected=gate.detected)
                else:projection,changed=near.update(f,image)
                if projection is None:fitted=None;detail={}
                elif changed:
                    fitted,detail=refine(image,projection)
                    refreshes.append(dict(frame=f,scene=gate.scene_id,**detail))
            near.history.clear()
            state="REFINED" if fitted else "FALLBACK" if projection else "UNAVAILABLE"
            counts[state]+=1
            while True:
                vis=image.copy()
                selected=(fitted or projection) if mode=="refined" else projection
                draw(vis,selected)
                if selected is None and accepted and near.provisional is not None:
                    draw(vis,{"H":near.provisional.projection().H.tolist(),"geometry_held":True})
                lines=[f"Frame {f} | {mode.upper()} | {state} | scene {gate.scene_id}",
                       f"Near fit: {detail.get('near_shift_px',detail.get('failed'))}",
                       "V switch | L mark wrong | Space pause/play | D next | Q quit"]
                for i,line in enumerate(lines):
                    y=28+i*25
                    cv2.putText(vis,line,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.62,(0,0,0),4,cv2.LINE_AA)
                    cv2.putText(vis,line,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow(window,vis)
                key=cv2.waitKey(40 if paused else max(1,round(1000/fps)))&255
                if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                    stop=True;break
                if key in (ord("v"),ord("V")):
                    mode="refined" if mode=="original" else "original";paused=True;continue
                if key in (ord("l"),ord("L")):
                    marks[(f,mode)]=dict(frame=f,mode=mode,state=state,detail=detail)
                    print("Bad alignment:",marks[(f,mode)],flush=True);paused=True;continue
                if key==32:paused=not paused
                if key in (ord("d"),ord("D")):paused=True;break
                if not paused:break
            f+=1
            if stop:break
    finally:cap.release();cv2.destroyAllWindows()
    out=dict(frames=f,counts=dict(counts),refreshes=refreshes,marked_bad=list(marks.values()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,indent=2))
    print("Reviewed:",f,"frames")
    print("States:",dict(counts))
    print("Refinement refresh results:",dict(Counter(r.get("failed","success") for r in refreshes)))
    print("Bad alignment marks:",out["marked_bad"])
    print("Saved:",a.output)
    print("Visual experiment only; paint centres are not certified outer edges. No production changes.")

if __name__=="__main__":main()
