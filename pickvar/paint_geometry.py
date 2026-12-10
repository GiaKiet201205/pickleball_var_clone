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


def measure_full_court(image,projection,points,scale,full_court=True):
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
    return data


def classify_point(data,point,band,scale,full_court=True,valid=True):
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


def stable_binary_code(proposal_status,status,sensitivity):
    """Binary estimate only when all three diagnostic bands agree."""
    if proposal_status=="retained" and status in ("IN","OUT") and len(sensitivity)==3 and set(sensitivity.values())=={status}:
        return 1 if status=="IN" else 2
    return None


def estimate_retained_geometry(video,events,proxies,snapshots,meta,check=None):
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
            point=proxy.get("contact_image_xy") if proxy.get("status")=="proxy" else None
            pairs.append((e,point,proxy.get("status","not_audited")))
        data=measure_full_court(image,projection,[p for _,p,_ in pairs],scale)
        for e,point,proxy_status in pairs:
            result=classify_point(data,point,bands[1],scale,valid=projection is not None)
            sensitivity={str(b):classify_point(data,point,b,scale,valid=projection is not None)["geometric_status"] for b in bands}
            code=stable_binary_code("retained",result["geometric_status"],sensitivity)
            row=dict(frame=f,source=e["source"],snapshot_frame=k,contact=point,proxy_status=proxy_status,
                     geometry=result,sensitivity=sensitivity,estimated=True,review_only=True)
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


def public_landing_estimates(events,geometry_result):
    """Expose binary *estimates*, not confirmed bounces or official calls.

    Never use manual labels, legacy verdicts, deferred proposals or ambiguous
    geometry to fill missing codes. Keep the original ground evidence intact.
    """
    rows={(int(row["frame"]),row["source"]):row for row in geometry_result["rows"]}
    result=[]
    for e in events:
        if e.get("type")!="bounce" or e.get("proposal_status")!="retained":continue
        row=rows.get((int(e["frame"]),e["source"]))
        if row is None:continue
        code=stable_binary_code("retained",row["geometry"]["geometric_status"],row["sensitivity"])
        if code is None or row.get("diagnostic_binary_code")!=code or row.get("contact") is None:continue
        verdict="IN" if code==1 else "OUT"
        result.append(dict(type="bounce",frame=int(e["frame"]),frame_exact=float(e["frame_exact"]),
            t=float(e["t"]),image_xy=row["contact"],source=e["source"],scene_id=e.get("scene_id"),
            verdict=verdict,decision_code=code,estimated=True,needs_review=True,
            review_only=True,ground_contact=e.get("ground_contact","unconfirmed"),
            result_kind="single_camera_estimate",court_half=row["geometry"].get("court_half"),
            rule_reason="inside_court" if code==1 else "outside_court",
            line_call_confidence="estimated"))
    return sorted(result,key=lambda e:e["frame_exact"])
