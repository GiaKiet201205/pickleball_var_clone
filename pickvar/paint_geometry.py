"""Measured paint geometry shared by offline audits and single-camera pipeline.

All outputs are conditional 2D estimates, never certified ground contact.
"""
import bisect
from collections import Counter
import cv2
import numpy as np
from .court import CourtHomography,COURT_W,COURT_L,NVZ_Y0,NET_Y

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


NAMES=("left","right","baseline","kitchen")
OUTER=("left","right","baseline")


def service_geometry(edges,point,band):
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


def classify(edges,kitchen,net,p,band,scale):
    base=service_geometry(edges,p,band)
    if base["geometric_status"]!="UNKNOWN" or base["reason"]!="near_kitchen_or_beyond_measured_scope":
        return dict(base,scope="service_v1")
    p=np.asarray(p,float)
    out=dict(scope="near_kitchen",geometric_status="UNKNOWN",review_band_px=band)
    if net is None:return dict(out,reason="net_reference_unavailable")
    net_d=distance(net,p)
    guard=max(10*scale,2*band)
    out.update(net_reference_distance_px=round(net_d,3),net_guard_px=guard)
    if net_d<=guard:return dict(out,reason="near_net_or_far_scope")
    # Scope is bounded by the kitchen and projected net cross-sections;
    # an interior point need not have a perpendicular foot on a short
    # sideline segment. Use half-planes rather than segment projection.
    bounds={};sources={};distances={}
    for name in ("left","right","baseline"):
        service=distance(edges[name]["negative_edge"]["line"],p)
        if not np.isfinite(service):return dict(out,reason="invalid_distance")
        if name=="baseline":
            bounds[name]=[service-band,service+band]
            sources[name]="direct_service"
        elif kitchen.get(name) is not None:
            direct=distance(kitchen[name]["negative_edge"]["line"],p)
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


def far_projection(projection):
    """Rotate court coordinates 180 degrees, preserving image winding.

    The far baseline becomes y=0 and the far kitchen becomes NVZ_Y0.
    The existing near-half edge fitter/classifier can then be reused.
    The projected far paint is only a search seed, never measured evidence.
    """
    rotate=np.array([[-1.,0.,COURT_W],[0.,-1.,COURT_L],[0.,0.,1.]])
    return dict(projection,H=(rotate@np.asarray(projection["H"],float)).tolist())



def select_snapshot(snapshots,keys,spans,frame,fps):
    i=bisect.bisect_right(keys,frame)-1
    k=keys[i] if i>=0 else None
    snap=snapshots.get(k,{})
    span=next((s for s in spans if s["start"]<=frame<=s["end"]),None)
    valid=(k is not None and snap.get("state")=="REFINED" and snap.get("projection") is not None
           and span is not None and span["start"]<=k and snap["scene_id"]==span["scene_id"]
           and frame-k<=max(1,round(fps*.25)))
    return k,snap.get("projection") if valid else None


OUTER_NAMES=("far_baseline","right","near_baseline","left")
OUTER_RECOVERY_REASONS=("missing_measured_edges","edge_extension_not_supported")
OUTSIDE_RECOVERY_REASONS=OUTER_RECOVERY_REASONS+("inferred_sideline_review_only","near_net_or_far_scope",
                                              "far_geometry_unavailable","far_net_reference_conflict",
                                              "net_reference_unavailable")


def select_base_projection(snapshots,keys,spans,frame,fps):
    """Independent search seed from the original full court detector.
    Never cross a scene or borrow a held/stale geometry as measured paint.
    """
    i=bisect.bisect_right(keys,frame)-1
    if i<0:return None
    k=keys[i]
    span=next((s for s in spans if s["start"]<=frame<=s["end"]),None)
    p=snapshots.get(k)
    if (p is None or span is None or k<span["start"]
            or frame-k>max(1,round(fps*.25)) or p.get("geometry_held")
            or p.get("orientation","baseline")!="baseline"):
        return None
    return p if p.get("H") is not None else None


def outer_polygon(edges,seed_corners,scale):
    """Validate four directly measured outer lines as a convex court.
    The reference corners constrain the fit, not the final signed distances.
    """
    if not all(edges.get(name) for name in OUTER_NAMES):return None
    seed=np.asarray(seed_corners,float)
    if seed.shape!=(4,2) or not np.isfinite(seed).all():return None
    interior=np.mean(seed,axis=0)
    lines=[]
    for name in OUTER_NAMES:
        line=np.asarray(edges[name]["negative_edge"]["line"],float)
        if line.shape!=(3,) or not np.isfinite(line).all():return None
        norm=np.linalg.norm(line[:2])
        if norm<1e-8:return None
        line=line/norm
        if float(line@np.r_[interior,1.])<=0:return None
        lines.append(line)
    corners=[]
    for i in range(4):
        q=np.cross(lines[i-1],lines[i])
        if not np.isfinite(q).all() or abs(q[2])<1e-8:return None
        corners.append(q[:2]/q[2])
    corners=np.asarray(corners,float)
    if not np.isfinite(corners).all() or not cv2.isContourConvex(corners.astype(np.float32)):return None
    a=cv2.contourArea(seed.astype(np.float32),oriented=True)
    b=cv2.contourArea(corners.astype(np.float32),oriented=True)
    if abs(a)<1 or not .75<=b/a<=1.25:return None
    if np.linalg.norm(corners-seed,axis=1).max()>max(12.,18*scale):return None
    if any(float(line@np.r_[np.mean(corners,axis=0),1.])<=0 for line in lines):return None
    return dict(lines={name:line.tolist() for name,line in zip(OUTER_NAMES,lines)},corners=corners.tolist())


def measure_outer_edges(image,projection,scale):
    """Same-frame V1/V2 measurements of the actual outer painted boundary.
    Unlike service-box geometry, kitchen is not required for rally IN/OUT.
    """
    if projection is None:return None,{}
    try:
        seed=CourtHomography(projection["H"]).court_to_image(
            [[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
    except (ValueError,np.linalg.LinAlgError):
        return None,{}
    if not np.isfinite(seed).all() or not cv2.isContourConvex(seed.astype(np.float32)):return None,{}
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[:,:,1]
    from .line_edges_local import fit_edges_local
    edges={}
    for i,name in enumerate(OUTER_NAMES):
        a,b=seed[i],seed[(i+1)%4]
        fit=fit_edges(gray,sat,a,b,scale,min_length=30)
        if fit is None:fit=fit_edges_local(gray,sat,a,b,scale,min_length=30)
        edges[name]=fit
    return seed,edges



def measure_outer_polygon(image,projection,scale):
    seed,edges=measure_outer_edges(image,projection,scale)
    if seed is None:return None,[]
    return outer_polygon(edges,seed,scale),[name for name in OUTER_NAMES if edges.get(name) is None]


def measured_outer_edge_outside(observations,point,band,scale):
    """OUT needs one directly observed violated boundary; IN needs a closed court.

    Each available seed measurement must agree for the chosen side. Extend a
    measured line only by a bounded distance, increasing the illustrative margin.
    This never infers a hidden line from the opposite sideline or kitchen.
    """
    p=np.asarray(point,float)
    if p.shape!=(2,) or not np.isfinite(p).all():return None
    proofs=[]
    for index,name in enumerate(OUTER_NAMES):
        samples=[]
        for observation in observations:
            seed=np.asarray(observation['corners'],float);edge=observation['edges'].get(name)
            if seed.shape!=(4,2) or not np.isfinite(seed).all() or not edge:continue
            item=edge.get('negative_edge',{})
            line=np.asarray(item.get('line'),float);ends=np.asarray(item.get('endpoints'),float)
            if line.shape!=(3,) or ends.shape!=(2,2) or not np.isfinite(line).all() or not np.isfinite(ends).all():continue
            norm=float(np.linalg.norm(line[:2]));v=ends[1]-ends[0];length=float(np.linalg.norm(v))
            if norm<1e-8 or length<30*scale:continue
            line=line/norm
            if distance(line,seed.mean(axis=0))<=0:continue
            if max(abs(distance(line,seed[index])),abs(distance(line,seed[(index+1)%4])))>max(12.,18*scale):continue
            rms=float(edge.get('fit_rms_px',float('inf')))
            if not np.isfinite(rms) or rms<0 or rms>2.2*scale or edge.get('samples',0)<20:continue
            along=float((p-ends[0])@v/(length*length))
            if not -.5<=along<=1.5:continue
            lo,hi=edge.get('sampled_fraction',[.1,.9])
            if hi-lo<.5:continue
            extrapolation=max(0.,lo-along,along-hi)*length
            uncertainty=band+2*rms+.01*extrapolation
            d=distance(line,p)
            samples.append(dict(distance_px=d,uncertainty_px=uncertainty,outer=ends.tolist()))
        if not samples:continue
        low=min(q['distance_px']-q['uncertainty_px'] for q in samples)
        high=max(q['distance_px']+q['uncertainty_px'] for q in samples)
        if high<0:
            proofs.append((high,dict(geometric_status='OUT',reason='measured_outer_edge_out_review_only',
                scope='visible_outer_boundary',nearest_limit_edge=name,
                signed_margin_interval_px=[round(low,3),round(high,3)],review_band_px=band,
                measured_outline_count=len(samples),paint_edges=[dict(name=name,outer=q['outer']) for q in samples])))
    return min(proofs,key=lambda q:q[0])[1] if proofs else None


def outer_polygon_geometry(polygons,point,band):
    """A convex, fully measured outline is a set of four half-planes.
    No perpendicular foot on a short service segment is required.
    Conflicting independently seeded measurements are not resolved by guessing.
    """
    if not polygons:return dict(geometric_status="UNKNOWN",reason="outer_polygon_unavailable")
    p=np.asarray(point,float)
    if p.shape!=(2,) or not np.isfinite(p).all():
        return dict(geometric_status="UNKNOWN",reason="invalid_point")
    margins=[]
    for poly in polygons:
        margins.append(min(distance(line,p) for line in poly["lines"].values()))
    if not np.isfinite(margins).all():return dict(geometric_status="UNKNOWN",reason="invalid_distance")
    low=min(margins);high=max(margins)
    status="IN" if low>band else "OUT" if high< -band else "CLOSE"
    return dict(geometric_status=status,reason="measured_outer_polygon_review_only",
                scope="full_outer_polygon",signed_margin_px=[round(low,3),round(high,3)],
                measured_outline_count=len(polygons),review_band_px=band)


def measure_full_court(image,projection,points,scale,full_court=True,base_projection=None):
    data=dict(edges={},kitchen={},reasons={},net=None,far_edges={},far_kitchen={},
              far_reasons={},far_net=None,far_attempted=False)
    if projection is None:return data
    hom=CourtHomography(projection["H"])
    data["edges"]=audit_frame(image,projection,local_contrast=True)
    data["kitchen"],data["reasons"]=measure(image,hom,data["edges"],scale,local_contrast=True)
    data["net"]=net_reference(hom)
    if full_court and data["net"] is not None and any(
            p is not None and distance(data["net"],p)<0 for p in points):
        data["far_attempted"]=True
        rotated=far_projection(projection)
        far_hom=CourtHomography(rotated["H"])
        data["far_edges"]=audit_frame(image,rotated,local_contrast=True)
        data["far_kitchen"],data["far_reasons"]=measure(image,far_hom,data["far_edges"],scale,local_contrast=True)
        data["far_net"]=net_reference(far_hom)
    # Keep the established path as first choice. Refit a complete outer
    # outline only if it failed for missing edges or short segment support.
    if full_court and any(_classify_half_point(data,p,b*scale,scale)["reason"] in OUTSIDE_RECOVERY_REASONS
                          for p in points if p is not None for b in (3,5,8)):
        data["outer_polygons"]=[]
        data["outer_boundary_observations"]=[]
        data["outer_measurement"]={}
        for label,seed in (("refined",projection),("base",base_projection)):
            if seed is None:continue
            corners,edges=measure_outer_edges(image,seed,scale)
            missing=[name for name in OUTER_NAMES if not edges.get(name)]
            poly=outer_polygon(edges,corners,scale) if corners is not None else None
            data["outer_measurement"][label]=dict(valid=poly is not None,missing=missing)
            if corners is not None:
                data["outer_boundary_observations"].append(dict(corners=corners.tolist(),edges=edges))
            if poly is not None:data["outer_polygons"].append(poly)
    return data


def _classify_half_point(data,point,band,scale,full_court=True,valid=True):
    def unknown(reason):return dict(geometric_status="UNKNOWN",reason=reason)
    if point is None:return unknown("contact_unavailable")
    if not valid:return unknown("geometry_unavailable")
    net=data["net"]
    if net is None:return unknown("net_reference_unavailable")
    d=distance(net,point)
    guard=max(10*scale,2*band)
    if full_court and d < -guard:
        far_net=data["far_net"]
        if far_net is None:return dict(unknown("far_geometry_unavailable"),court_half="far")
        if distance(far_net,point)<=guard:return dict(unknown("far_net_reference_conflict"),court_half="far")
        return dict(classify(data["far_edges"],data["far_kitchen"],far_net,point,band,scale),court_half="far")
    if d<=guard:return unknown("near_net_or_far_scope")
    result=classify(data["edges"],data["kitchen"],net,point,band,scale)
    return dict(result,court_half="near") if full_court else result


def classify_point(data,point,band,scale,full_court=True,valid=True):
    result=_classify_half_point(data,point,band,scale,full_court=full_court,valid=valid)
    if (full_court and valid and point is not None and result["reason"] in OUTSIDE_RECOVERY_REASONS):
        outside=measured_outer_edge_outside(data.get("outer_boundary_observations",[]),point,band,scale)
        if outside is not None:
            return dict(outside,original_reason=result["reason"],court_half=result.get("court_half"))
    if (full_court and result["reason"] in OUTER_RECOVERY_REASONS
            and data.get("outer_polygons")):
        fallback=outer_polygon_geometry(data["outer_polygons"],point,band)
        fallback["original_reason"]=result["reason"]
        fallback["court_half"]=result.get("court_half")
        return fallback
    return result


def stable_binary_code(proposal_status,status,sensitivity):
    """Binary estimate only when all three diagnostic bands agree."""
    if proposal_status=="retained" and status in ("IN","OUT") and len(sensitivity)==3 and set(sensitivity.values())=={status}:
        return 1 if status=="IN" else 2
    return None


def contact_frame_projection(image,reference=None):
    """Reacquire a search seed on the actual impact frame, then measure paint.

    This repairs stale/missing half-second snapshots, never reuses an old
    homography as current evidence. Main-view/outline checks still apply.
    """
    from .court_detection import detect_court_from_lines
    from .near_paint_hybrid import hybrid_snapshot
    detected=detect_court_from_lines(image)
    if detected is None or detected.supports.get('side_on'):return None,None
    try:
        seed=dict(H=detected.projection().H.tolist(),orientation='baseline',geometry_held=False,
                  source='same_frame_court_search')
    except (ValueError,cv2.error,np.linalg.LinAlgError):return None,None
    if reference is not None:
        world=[[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]]
        try:
            old=CourtHomography(reference['H']).court_to_image(world)
            current=CourtHomography(seed['H']).court_to_image(world)
        except (ValueError,np.linalg.LinAlgError):return None,None
        if (not np.isfinite(old).all() or not np.isfinite(current).all() or
                np.linalg.norm(old-current,axis=1).mean()>.08*np.hypot(*image.shape[:2])):return None,None
    refined,_=hybrid_snapshot(image,seed)
    return refined or seed,seed


def estimate_retained_geometry(video,events,proxies,snapshots,meta,check=None,base_snapshots=None):
    """Read original frames at retained proposals; never infer or write media.

    Output estimates are separate from official events. No manual annotations.
    """
    check=check or (lambda:None)
    width,height=int(meta["width"]),int(meta["height"])
    scale=max(width,height)/1280.
    bands=[3*scale,5*scale,8*scale]
    snaps={int(k):v for k,v in snapshots.items()}
    keys=sorted(snaps)
    spans=meta["analysis_spans"]
    base_snaps={int(k):v for k,v in (base_snapshots or {}).items()}
    base_keys=sorted(base_snaps)
    wanted={}
    for event in events:
        if event.get("proposal_status")=="retained":
            wanted.setdefault(int(event["frame"]),[]).append(event)
    by_key={(int(p["frame"]),p["source"]):p for p in proxies}
    rows=[]
    def add_rows(f,image):
        k,projection=select_snapshot(snaps,keys,spans,f,meta["fps"])
        pairs=[]
        for e in wanted[f]:
            proxy=by_key.get((f,e["source"]),{})
            if proxy and proxy.get("candidate_image_xy")!=e.get("image_xy"):
                raise ValueError(f"Contact proxy mismatch: {f}")
            point=proxy.get("contact_image_xy") if proxy.get("status") in ("proxy","fitted_proxy","bounded_proxy") else None
            extra=float(proxy.get("extra_margin_px",0.)) if proxy.get("status") in ("fitted_proxy","bounded_proxy") else 0.
            if proxy.get("status") in ("fitted_proxy","bounded_proxy") and (not np.isfinite(extra) or extra<=0):point=None;extra=0.
            pairs.append((e,point,proxy,extra))
        base_projection=select_base_projection(base_snaps,base_keys,spans,f,meta["fps"])
        data=measure_full_court(image,projection,[p for _,p,_,_ in pairs],scale,base_projection=base_projection)
        old_results=[classify_point(data,point,bands[1]+extra,scale,valid=projection is not None)
                     for _,point,_,extra in pairs]
        fresh_projection=None;fresh_data=None
        if any(point is not None and result["geometric_status"]=="UNKNOWN" and
               (projection is None or result["reason"] in OUTSIDE_RECOVERY_REASONS)
               for (_,point,_,_),result in zip(pairs,old_results)):
            fresh_projection,fresh_base=contact_frame_projection(image,base_projection or projection)
            if fresh_projection is not None:
                fresh_data=measure_full_court(image,fresh_projection,[p for _,p,_,_ in pairs],scale,base_projection=fresh_base)
        for (e,point,proxy,extra),previous in zip(pairs,old_results):
            proxy_status=proxy.get("status","not_audited")
            row_data,row_projection,row_frame=data,projection,k
            if fresh_data is not None and previous["geometric_status"]=="UNKNOWN":
                fresh=classify_point(fresh_data,point,bands[1]+extra,scale)
                old_votes={classify_point(data,point,b+extra,scale,valid=projection is not None)["geometric_status"] for b in bands}
                opposite={"IN","OUT"}-{fresh["geometric_status"]}
                if fresh["geometric_status"] in ("IN","OUT","CLOSE") and not old_votes.intersection(opposite):
                    row_data,row_projection,row_frame=fresh_data,fresh_projection,f
            result=classify_point(row_data,point,bands[1]+extra,scale,valid=row_projection is not None)
            sensitivity={str(b):classify_point(row_data,point,b+extra,scale,valid=row_projection is not None)["geometric_status"] for b in bands}
            # Recheck the actual contact proxy too: a late paint refinement
            # cannot transform an airborne/poster point into a floor landing.
            from .bounce_v81 import above_visible_floor
            floor_snapshot=base_projection or row_projection
            if floor_snapshot is not None:
                floor_snapshot=dict(floor_snapshot,orientation=floor_snapshot.get("orientation","baseline"))
            if (above_visible_floor(floor_snapshot,point,scale) or
                    above_visible_floor(floor_snapshot,e.get("image_xy"),scale)):
                rows.append(dict(frame=f,source=e["source"],snapshot_frame=row_frame,
                    contact=None,proxy_status="rejected",geometry=dict(geometric_status="UNKNOWN",reason="above_floor_limit"),
                    sensitivity={str(b):"UNKNOWN" for b in bands},estimated=True,review_only=True))
                continue
            code=stable_binary_code("retained",result["geometric_status"],sensitivity)
            original=None
            if code is None and result["geometric_status"] in ("IN","OUT","CLOSE"):
                from .line_call_extensions import precision_geometry
                precision=precision_geometry(row_data,row_projection,point,proxy,scale)
                if precision is not None and precision["geometric_status"] in ("IN","OUT"):
                    # Never reverse any explicit old band vote.
                    label=precision["geometric_status"]
                    if not (set(sensitivity.values()) & ({"IN","OUT"}-{label})):
                        original=dict(geometry=result,sensitivity=sensitivity)
                        result=precision
                        code=1 if label=="IN" else 2
            row=dict(frame=f,source=e["source"],snapshot_frame=row_frame,contact=point,proxy_status=proxy_status,
                     geometry=result,sensitivity=sensitivity,estimated=True,review_only=True,
                     contact_method=proxy.get("method"),extra_margin_px=extra)
            if row_frame==f and row_data is fresh_data:
                row["projection_recovery"]="same_frame_paint_recheck"
                row["previous_geometry"]=previous
            if original is not None:row["original_geometry_audit"]=original
            if proxy.get("recovery_reason"):row["recovery_reason"]=proxy["recovery_reason"]
            if "outer_measurement" in row_data:row["outer_measurement"]=row_data["outer_measurement"]
            if code is not None:row["diagnostic_binary_code"]=code
            rows.append(row)
    if wanted:
        cap=cv2.VideoCapture(str(video))
        try:
            if not cap.isOpened():raise RuntimeError("Cannot open geometry video")
            for f in range(max(wanted)+1):
                check()
                ok,image=cap.read()
                if not ok:raise RuntimeError(f"Cannot decode geometry frame {f}")
                if f not in wanted:continue
                if image.shape[:2]!=(height,width):raise RuntimeError("Geometry dimensions mismatch")
                add_rows(f,image)
        finally:cap.release()
    counts=Counter(r["diagnostic_binary_code"] for r in rows if "diagnostic_binary_code" in r)
    return dict(rows=rows,diagnostic_binary_counts=dict(counts),withheld_count=sum("diagnostic_binary_code" not in r for r in rows),
                review_only=True,estimated=True,note="Conditional single-camera geometry; no official bounce calls.")


def public_contact_markers(events, geometry_result):
    """Retain localized contact candidates even when line geometry is ambiguous.

    A marker remains a review estimate. Deferred strokes and extrapolated
    landings cannot enter this channel, and no IN/OUT verdict is inferred.
    """
    rows={(int(row['frame']),row['source']):row for row in geometry_result['rows']}
    markers=[]
    for event in events:
        if (event.get('type')!='bounce' or event.get('proposal_status')!='retained'
                or event.get('short_exit_estimate') or event.get('marker_only')):continue
        row=rows.get((int(event['frame']),event['source']))
        if row is None or row.get('proxy_status') not in ('proxy','fitted_proxy','bounded_proxy'):continue
        point=row.get('contact')
        if point is None or np.shape(point)!=(2,) or not np.isfinite(point).all():continue
        time=event.get('t')
        if time is None or not np.isfinite(time):continue
        markers.append(dict(type='bounce',frame=event['frame'],frame_exact=event.get('frame_exact',float(event['frame'])),t=time,
            image_xy=list(point),scene_id=event.get('scene_id'),
            source=event['source'],result_kind='contact_review_marker',
            needs_review=True,ground_contact=event.get('ground_contact','unconfirmed')))
    return sorted(markers,key=lambda e:e['t'])


def apply_default_in(calls, markers):
    """User policy: localized review contacts default to IN; retain measured OUT.

    Preserve ground evidence and provenance. This policy does not turn a
    deferred stroke, forecast, or absent observation into a floor contact.
    """
    result=list(calls)
    published={(e['frame'],e['source']) for e in calls}
    for marker in markers:
        if (marker['frame'],marker['source']) in published:continue
        result.append(dict(marker,frame_exact=float(marker.get('frame_exact',marker['frame'])),
            verdict='IN',decision_code=1,result_kind='single_camera_estimate',
            decision_method='user_default_in',rule_reason='default_in',
            estimated=True,line_call_confidence='estimated',review_only=True))
        published.add((marker['frame'],marker['source']))
    return sorted(result,key=lambda e:e.get('frame_exact',e['frame']))


def apply_court_bounds(calls, markers, projections, spans=None):
    """Classify localized contacts by the detected outline: boundary is IN.

    Retain existing measured calls. Convert unclassified contacts and obsolete
    default-IN entries using the same court polygon shown on the video.
    """
    snapshots = {int(f): p for f, p in (projections or {}).items()}
    keys = sorted(snapshots)
    result = {(e['frame'], e.get('source')): dict(e) for e in calls}
    candidates = {(e['frame'], e.get('source')): e for e in markers}
    candidates.update({k: e for k, e in result.items() if e.get('decision_method') == 'user_default_in'})
    for key, marker in candidates.items():
        if key in result and result[key].get('decision_method') != 'user_default_in':continue
        point = marker.get('image_xy')
        if point is None or np.shape(point) != (2,) or not np.isfinite(point).all():continue
        frame = float(marker.get('frame_exact', marker['frame']))
        lower = -np.inf
        if spans:
            span = next((s for s in spans if s['start'] <= frame <= s['end']), None)
            if span is None:continue
            if marker.get('scene_id') is not None and marker['scene_id'] != span.get('scene_id'):continue
            lower = span['start']
        index = bisect.bisect_right(keys, frame) - 1
        polygon = None
        while index >= 0 and keys[index] >= lower:
            snapshot = snapshots[keys[index]]
            if snapshot and snapshot.get('corners') is not None:
                corners = np.asarray(snapshot['corners'], np.float32)
                if (corners.shape == (4, 2) and np.isfinite(corners).all()
                        and cv2.isContourConvex(corners) and abs(cv2.contourArea(corners)) > 1e-3):
                    polygon = corners
                    break
            index -= 1
        if polygon is None:
            if key in result and result[key].get('decision_method') == 'user_default_in':result.pop(key)
            continue
        verdict = 'IN' if cv2.pointPolygonTest(polygon, tuple(map(float, point)), True) >= -1e-4 else 'OUT'
        result[key] = dict(marker, frame_exact=frame, verdict=verdict,
            decision_code=1 if verdict == 'IN' else 2, result_kind='single_camera_estimate',
            decision_method='detected_court_bounds', rule_reason='inside_court' if verdict == 'IN' else 'outside_court',
            estimated=True, line_call_confidence='estimated', needs_review=False)
    return sorted(result.values(), key=lambda e: e.get('frame_exact', e['frame']))


def public_landing_estimates(events,geometry_result):
    """Expose binary *estimates*, not confirmed bounces or official calls.

    Never use manual labels, legacy verdicts, deferred proposals or ambiguous
    geometry to fill missing codes. Keep the original ground evidence intact.
    """
    rows={(int(row["frame"]),row["source"]):row for row in geometry_result["rows"]}
    result=[]
    for e in events:
        if e.get("marker_only") or e.get("type")!="bounce" or e.get("proposal_status")!="retained":continue
        row=rows.get((int(e["frame"]),e["source"]))
        if row is None:continue
        status=row["geometry"]["geometric_status"]
        if (status=="OUT" and e.get("source") in ("measured_rally_floor","short_exit_floor") and
                e.get("court_context_verified") is False):continue
        code=stable_binary_code("retained",status,row["sensitivity"])
        if row["geometry"].get("reason")=="paired_paint_local_review_only":
            # Independent local policy; preserve the actual legacy band votes.
            g=row["geometry"]
            margin=g.get("signed_margin_px");uncertainty=g.get("local_margin_px")
            code=None
            if (row.get("proxy_status")=="proxy" and g.get("paint_edges")
                    and margin is not None and uncertainty is not None and uncertainty>0
                    and not (set(row["sensitivity"].values()) & ({"IN","OUT"}-{status}))):
                if status=="IN" and margin>uncertainty:code=1
                elif status=="OUT" and margin< -uncertainty:code=2
        if code is None or row.get("diagnostic_binary_code")!=code or row.get("contact") is None:continue
        if e.get("short_exit_estimate") and (code!=2 or e.get("court_context_verified") is not True):continue
        verdict="IN" if code==1 else "OUT"
        result.append(dict(type="bounce",frame=int(e["frame"]),frame_exact=float(e["frame_exact"]),
            t=float(e["t"]),image_xy=row["contact"],source=e["source"],scene_id=e.get("scene_id"),
            verdict=verdict,decision_code=code,estimated=True,needs_review=True,
            review_only=True,ground_contact=e.get("ground_contact","unconfirmed"),
            result_kind="trajectory_landing_estimate" if e.get("short_exit_estimate") else "single_camera_estimate",
            evidence_frames=e.get("evidence_frames",[]),
            court_half=row["geometry"].get("court_half"),
            contact_method=row.get("contact_method"),
            decision_method=row["geometry"].get("reason","measured_geometry_review_only"),paint_edges=row["geometry"].get("paint_edges",[]),
            rule_reason="inside_court" if code==1 else "outside_court",
            line_call_confidence="estimated",
            **({"occluded":True,"contact_interval_frames":e.get("contact_interval_frames")} if e.get("occluded") else {})))
    return sorted(result,key=lambda e:e["frame_exact"])
