"""Review-only local contrast stripe fitting. No absolute white threshold."""
import cv2
import numpy as np
from .court import CourtHomography,COURT_W,COURT_L,NVZ_Y0
from .near_paint import refine as refine_v1


def fit_local(gray,a,b,scale):
    a,b=np.asarray(a,float),np.asarray(b,float)
    length=float(np.linalg.norm(b-a))
    if not np.isfinite(length) or length<60*scale:
        return None,dict(failed="short_segment")
    normal=np.array([-(b-a)[1],(b-a)[0]])/length
    radius=max(12,round(25*scale))
    pad=max(12,round(14*scale))
    t=np.linspace(.09,.91,80)
    offsets=np.arange(-radius-pad,radius+pad+1,dtype=np.float32)
    grid=(a+t[:,None]*(b-a))[:,None,:]+offsets[None,:,None]*normal
    x,y=grid[:,:,0].astype(np.float32),grid[:,:,1].astype(np.float32)
    if x.min()<1 or y.min()<1 or x.max()>=gray.shape[1]-1 or y.max()>=gray.shape[0]-1:
        return None,dict(failed="search_outside_image")
    lum=cv2.remap(gray,x,y,cv2.INTER_LINEAR)
    # Search a bright narrow ridge, relative to independently darker
    # flanks. All widths and offsets are in source-image pixels.
    centers=np.arange(-radius,radius+1)
    score=np.zeros((len(t),len(centers)),float)
    widths=np.zeros_like(score)
    flank=max(2,round(3*scale))
    for half in range(0,max(2,round(6*scale))+1):
        width=2*half+1
        gap=max(1,round(scale))
        for j,c in enumerate(centers):
            k=int(c+radius+pad)
            l,r=k-half,k+half+1
            if l-gap-flank<0 or r+gap+flank>lum.shape[1]:continue
            peak=lum[:,l:r].mean(axis=1)
            left=lum[:,l-gap-flank:l-gap].mean(axis=1)
            right=lum[:,r+gap:r+gap+flank].mean(axis=1)
            contrast=np.minimum(peak-left,peak-right)
            # A broad bright background step cannot satisfy both flanks.
            # Small penalty favors the narrowest adequate stripe.
            value=np.maximum(0,contrast-.35*width)
            better=value>score[:,j]
            score[better,j]=value[better];widths[better,j]=width
    # Global coherent line hypotheses; each sample must show local support.
    # Bound orientation and offset by the initial court projection.
    tol=max(1.5,2*scale)
    shifts=np.arange(-radius+2,radius-1,1)
    max_delta=min(radius, max(4,round(.06*length)))
    changes=np.arange(-max_delta,max_delta+1,2)
    best=None;alternatives=[]
    ii=np.arange(len(t))
    for c in shifts:
        for delta in changes:
            pred=c+(t-.5)*delta
            if max(abs(c-delta/2),abs(c+delta/2))>radius-2:continue
            # Score only at the predicted ridge, allow +/-1 pixel rounding.
            j=np.clip(np.rint(pred).astype(int)+radius,1,len(centers)-2)
            js=np.stack([j-1,j,j+1],axis=1)
            values=score[ii[:,None],js]
            k=values.argmax(axis=1)
            selected=js[ii,k];v=values[ii,k]
            good=v>=9
            if good.sum()<30 or np.ptp(t[good])<.55 or len(set((t[good]*4).astype(int)))<3:continue
            quality=float(np.minimum(v[good],45).sum())-.12*abs(c)*len(t)
            item=(quality,int(c),int(delta),selected,good)
            alternatives.append(item)
            if best is None or quality>best[0]:best=item
    if best is None:return None,dict(failed="no_coherent_ridge")
    quality,c,delta,selected,good=best
    # Reject similarly supported, distinctly separate bright stripes.
    for other in alternatives:
        _,oc,od,_,_=other
        separation=max(abs(c-oc-(delta-od)/2),abs(c-oc+(delta-od)/2))
        if abs(c-oc)>max(5,5*scale) and separation>max(6,6*scale) and other[0]>=.90*quality:
            return None,dict(failed="ambiguous_parallel_ridges",offset_px=c,alternate_offset_px=oc)
    positions=centers[selected].astype(float)
    slope,intercept=np.polyfit(t[good],positions[good],1)
    residual=positions-(slope*t+intercept)
    good=good&(np.abs(residual)<=tol)
    if good.sum()<30 or np.ptp(t[good])<.55:return None,dict(failed="insufficient_refit")
    slope,intercept=np.polyfit(t[good],positions[good],1)
    rms=float(np.sqrt(np.mean((positions[good]-slope*t[good]-intercept)**2)))
    end=np.array([intercept,intercept+slope])
    if rms>tol or np.max(np.abs(end))>radius-2:return None,dict(failed="fit_limits")
    p=a+normal*end[0];q=b+normal*end[1]
    line=np.cross(np.r_[p,1.],np.r_[q,1.]);line/=np.linalg.norm(line[:2])
    detail=dict(samples=int(good.sum()),rms_px=round(rms,3),
                offset_px=end.tolist(),median_width_px=float(np.median(widths[ii[good],selected[good]])),
                median_score=round(float(np.median(score[ii[good],selected[good]])),2),
                endpoints=[p.tolist(),q.tolist()])
    return line,detail


def refine_local(frame,projection):
    if projection is None:return None,dict(failed="no_projection")
    scale=max(frame.shape[:2])/1280.
    target=np.float32([[0,NVZ_Y0],[COURT_W,NVZ_Y0],[COURT_W,0],[0,0]])
    corners=CourtHomography(projection["H"]).court_to_image(target)
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype(np.float32)
    stats={};lines=[]
    for i,name in enumerate(("kitchen","right","baseline","left")):
        line,detail=fit_local(gray,corners[i],corners[(i+1)%4],scale)
        stats[name]=detail;lines.append(line)
    missing=[k for k,d in stats.items() if "failed" in d]
    if missing:return None,dict(failed="missing_lines",missing=missing,lines=stats)
    points=[]
    for i in range(4):
        p=np.cross(lines[i-1],lines[i])
        if abs(p[2])<1e-8:return None,dict(failed="intersection",lines=stats)
        points.append(p[:2]/p[2])
    points=np.asarray(points,np.float32)
    if not np.isfinite(points).all() or not cv2.isContourConvex(points):
        return None,dict(failed="convexity",lines=stats)
    shift=float(np.linalg.norm(points-corners,axis=1).max())
    if shift>32*scale:return None,dict(failed="corner_shift",near_shift_px=shift,lines=stats)
    matrix=cv2.getPerspectiveTransform(points,target)
    try:
        full=CourtHomography(matrix).court_to_image([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
    except np.linalg.LinAlgError:
        return None,dict(failed="singular",lines=stats)
    if not np.isfinite(full).all() or not cv2.isContourConvex(full.astype(np.float32)):
        return None,dict(failed="extrapolation",lines=stats)
    return dict(projection,H=matrix.tolist(),corners=full.tolist(),geometry_held=True,
                geometry_verified=False,review_only=True,scope="near",boundary_reference="paint_center",
                source="experimental_local_contrast"),dict(lines=stats,near_shift_px=round(shift,3))


def compare(frame,projection):
    v1,d1=refine_v1(frame,projection)
    v2,d2=refine_local(frame,projection)
    return v1,d1,v2,d2
