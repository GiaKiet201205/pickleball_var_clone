"""Review-only local half-contrast paired paint edge measurements."""
import cv2
import numpy as np

def crossing(x0,x1,y0,y1,threshold):
    if abs(y1-y0)<1e-6:return (x0+x1)/2
    return x0+(x1-x0)*float(np.clip((threshold-y0)/(y1-y0),0,1))


def fit_edges_local(gray,sat,a,b,scale,min_length=60):
    a,b=np.asarray(a,float),np.asarray(b,float)
    length=float(np.linalg.norm(b-a))
    if not np.isfinite(length) or length<max(24.,min_length*scale):return None
    normal=np.array([-(b-a)[1],(b-a)[0]])/length
    radius=max(15,round(17*scale))
    offsets=np.arange(-radius,radius+.25,.5,dtype=np.float32)
    fractions=np.linspace(.10,.90,80)
    grid=(a+fractions[:,None]*(b-a))[:,None,:]+offsets[None,:,None]*normal
    x,y=grid[:,:,0].astype(np.float32),grid[:,:,1].astype(np.float32)
    if x.min()<1 or y.min()<1 or x.max()>=gray.shape[1]-1 or y.max()>=gray.shape[0]-1:return None
    lum=cv2.remap(gray,x,y,cv2.INTER_LINEAR)
    # Search a bright stripe near the refined centre, with independently
    # darker backgrounds. No absolute luminance or saturation threshold.
    center_limit=max(3,4*scale)
    centers=np.flatnonzero(np.abs(offsets)<=center_limit)
    flank=max(3,round(3*scale/.5));gap=max(1,round(scale/.5))
    max_width=max(8,12*scale)
    hypotheses=[]
    for k in centers:
        for half in range(0,round(max_width/2/.5)+1):
            l,r=k-half,k+half+1
            if l-gap-flank<0 or r+gap+flank>lum.shape[1]:continue
            core=lum[:,l:r]
            peak=np.percentile(core,80,axis=1)
            bg_l=np.median(lum[:,l-gap-flank:l-gap],axis=1)
            bg_r=np.median(lum[:,r+gap:r+gap+flank],axis=1)
            contrast=np.minimum(peak-bg_l,peak-bg_r)
            quality=contrast-.75*abs(float(offsets[k]))-.18*(2*half+1)*.5
            quality=np.where(contrast>=10,quality,-np.inf)
            hypotheses.append((k,l,r,peak,bg_l,bg_r,quality))
    if not hypotheses:return None
    scores=np.stack([h[-1] for h in hypotheses],axis=1)
    rows=[]
    for i,row in enumerate(lum):
        order=np.argsort(scores[i])[::-1]
        options=[]
        for j in order[:24]:
            k,l,r,peaks,lefts,rights,quality=hypotheses[j]
            if not np.isfinite(quality[i]):break
            peak=float(peaks[i]);left_bg=float(lefts[i]);right_bg=float(rights[i])
            tl=(peak+left_bg)/2;tr=(peak+right_bg)/2
            # Start at a supported point nearest the candidate centre.
            valid=np.flatnonzero(row[l:r]>=max(tl,tr))+l
            if not len(valid):continue
            seed=int(min(valid,key=lambda q:abs(int(q)-k)))
            il=seed;ir=seed
            while il>0 and row[il]>=tl:il-=1
            while ir<len(row)-1 and row[ir]>=tr:ir+=1
            if il==0 or ir==len(row)-1 or il==seed or ir==seed:continue
            low=crossing(offsets[il],offsets[il+1],row[il],row[il+1],tl)
            high=crossing(offsets[ir-1],offsets[ir],row[ir-1],row[ir],tr)
            width=high-low;mid=(low+high)/2
            if not max(.8,scale*.7)<=width<=max_width or abs(mid)>center_limit:continue
            # Require actual darker samples beyond each crossing, not
            # a bright plateau or the outer limit of the search window.
            if il-flank+1<0 or ir+flank>len(row):continue
            if min(peak-float(np.median(row[il-flank+1:il+1])),
                   peak-float(np.median(row[ir:ir+flank])))<8:continue
            options.append((float(quality[i])-.5*abs(mid),float(low),float(high)))
        if not options:continue
        options.sort(reverse=True)
        best=options[0];mid=(best[1]+best[2])/2
        if any(other[0]>=best[0]*.9 and abs((other[1]+other[2])/2-mid)>max(3,3*scale)
               for other in options[1:]):continue
        rows.append((fractions[i]*length,best[1],best[2]))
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

