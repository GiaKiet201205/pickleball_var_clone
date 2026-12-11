"""Single-camera local paint decisions and explicitly inferred court exits.

No trained line model, no stored media. Pixel margins are engineering
heuristics, not calibrated uncertainty or official ground-contact proof.
"""
import bisect
import math
import numpy as np
from .court import CourtHomography,COURT_W,COURT_L,NET_Y,NVZ_Y0,NVZ_Y1


def signed(line,point):
    line=np.asarray(line,float)
    return float(line@np.r_[point,1.]/max(np.linalg.norm(line[:2]),1e-9))


def paired_line_geometry(edges,point,scale,box,offset):
    """Use directly measured inner/outer paint, not the line center.
    Require all relevant sides and the local segment to support the decision.
    The bottom of the observed box is a contact proxy, not a footprint.
    """
    if box is None or abs(float(offset))>.35:return None
    p=np.asarray(point,float);b=np.asarray(box,float)
    if p.shape!=(2,) or b.shape!=(4,) or not np.isfinite(p).all() or not np.isfinite(b).all():return None
    h=b[3]-b[1]
    if h<=0 or b[2]<=b[0]:return None
    margins={};uncertainties={};segments=[]
    for name in ("left","right","baseline"):
        e=edges.get(name)
        if not e or not e.get("negative_edge") or not e.get("positive_edge"):return None
        outer,inner=e["negative_edge"],e["positive_edge"]
        d=signed(outer["line"],p);di=signed(inner["line"],p)
        if not np.isfinite([d,di]).all():return None
        width=d-di
        if width<.5 or width>max(12.,16*scale):return None
        a,z=np.asarray(outer["endpoints"],float)
        v=z-a;den=float(v@v)
        if den<=1:return None
        along=float((p-a)@v/den)
        rms=float(e.get("fit_rms_px",float("inf")))
        if not math.isfinite(rms) or rms<0 or rms>1.5*scale:return None
        margin=max(1.5*scale,2*rms+.12*h+abs(float(offset))*2*scale)
        margins[name]=d;uncertainties[name]=margin
        if abs(d)<=max(12*scale,margin*2):
            lo,hi=e.get("sampled_fraction",[.1,.9])
            if not max(-.03,lo-.10)<=along<=min(1.03,hi+.10):return None
        segments.append(dict(name=name,outer=outer["endpoints"],inner=inner["endpoints"]))
    # Only local boundary cases: preserve ordinary IN/OUT paths.
    nearest=min(margins,key=lambda k:margins[k])
    if abs(margins[nearest])>12*scale:return None
    low=min(margins[k]-uncertainties[k] for k in margins)
    high=min(margins[k]+uncertainties[k] for k in margins)
    state="IN" if low>0 else "OUT" if high<0 else "CLOSE"
    return dict(geometric_status=state,reason="paired_paint_local_review_only",
                scope="precision_near_to_far_kitchen",nearest_limit_edge=nearest,
                signed_margin_px=round(margins[nearest],3),local_margin_px=round(uncertainties[nearest],3),
                paint_edges=segments)


def precision_geometry(data,projection,point,proxy,scale):
    if projection is None or point is None or proxy.get("status")!="proxy":return None
    try:
        h=CourtHomography(projection["H"])
        x,y=h.image_to_court([point])[0]
    except (ValueError,np.linalg.LinAlgError):return None
    if not np.isfinite([x,y]).all() or y>NVZ_Y1:return None
    # No far-baseline precision requirement. Far kitchen is included.
    if y>=NET_Y:
        if y-NET_Y<.12:return None
        edges=dict(data["far_edges"])
        edges.update({k:data["far_kitchen"].get(k) for k in ("left","right")})
        half="far"
    else:
        if NET_Y-y<.12:return None
        edges=dict(data["edges"])
        if y>=NVZ_Y0:
            edges.update({k:data["kitchen"].get(k) for k in ("left","right")})
        half="near"
    result=paired_line_geometry(edges,point,scale,proxy.get("bbox"),proxy.get("timing_offset_frames",1.))
    if result is not None:result["court_half"]=half
    return result


def trajectory_exits(ball,spans,snapshots,events,fps,width,height):
    """Conservative product heuristic: measured outward flight, then no
    observed return. The marker is LAST SEEN, never a fabricated bounce.
    No cut, track switch, video end or simple airborne crossing alone counts.
    """
    if fps<=0:return []
    scale=max(width,height)/1280.
    points=sorted((p for p in ball if p.get("state")=="det"),key=lambda p:p["f"])
    frames=[int(p["f"]) for p in points]
    keys=sorted(int(k) for k in snapshots)
    snap={int(k):v for k,v in snapshots.items()}
    from .paint_geometry import select_snapshot
    out=[]
    for i in range(4,len(points)):
        p=points[i];f=int(p["f"]);seg=p.get("seg")
        if seg is None:continue
        # Wait for a short observed absence, including across new tracker IDs.
        delay=max(1,round(.6*fps))
        if i+1<len(points) and frames[i+1]<=f+delay:continue
        span=next((s for s in spans if s["start"]<=f<=s["end"]),None)
        if span is None or f+delay>span["end"]:continue
        if any(e.get("type")=="bounce" and e.get("proposal_status")=="retained"
               and f-round(.45*fps)<=e["frame"]<=f+delay for e in events):continue
        tail=points[i-4:i+1]
        if any(q.get("seg")!=seg or q["f"]<span["start"] or q.get("conf",0)<.05 for q in tail):continue
        if any(b-a>max(2,round(.10*fps)) or b<=a for a,b in zip(frames[i-4:i],frames[i-3:i+1])):continue
        xy=np.asarray([[q["x"],q["y"]] for q in tail],float)
        if not np.isfinite(xy).all():continue
        _,projection=select_snapshot(snap,keys,spans,f,fps)
        if projection is None or projection.get("geometry_held"):continue
        try:
            corners=CourtHomography(projection["H"]).court_to_image([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
        except (ValueError,np.linalg.LinAlgError):continue
        if not np.isfinite(corners).all():continue
        center=corners.mean(axis=0)
        distances=[]
        for a,b in zip(corners,np.roll(corners,-1,axis=0)):
            line=np.cross(np.r_[a,1.],np.r_[b,1.])
            if np.linalg.norm(line[:2])<1:break
            if signed(line,center)<0:line=-line
            distances.append(np.array([signed(line,q) for q in xy]))
        if len(distances)!=4:continue
        ds=np.array(distances)
        edge=int(np.argmin(ds[:,-1]));d=ds[edge]
        # Initial point inside or near boundary, then sustained travel out.
        # Require sizeable clearance from every plausible paint edge.
        if d[0]<-12*scale or not np.all(d[-3:]<-12*scale):continue
        if d[-1]>-28*scale or np.any(np.diff(d)>2*scale):continue
        if d[0]-d[-1]<35*scale:continue
        x,y=xy[-1]
        border=min(x,width-1-x,y,height-1-y)
        # Either exits at the visible image edge or travels well outside while
        # descending. Avoid simple high airborne crossings.
        if border>24*scale and not (d[-1]<-65*scale and xy[-1,1]-xy[0,1]>8*scale):continue
        if not (0<=x<width and 0<=y<height):continue
        if out and f-out[-1]["frame"]<round(fps):continue
        t=float(p.get("t",f/fps))
        if not math.isfinite(t):continue
        out.append(dict(type="trajectory_exit",frame=f,frame_exact=float(f),t=t,
                        image_xy=[float(x),float(y)],source="measured_trajectory_exit",
                        scene_id=span["scene_id"],verdict="OUT",decision_code=2,
                        estimated=True,needs_review=True,review_only=True,
                        ground_contact="unconfirmed",result_kind="trajectory_exit_estimate",
                        rule_reason="trajectory_exit",line_call_confidence="estimated",
                        evidence_frames=frames[i-4:i+1],signed_exit_margin_px=round(float(d[-1]),3)))
    return out
