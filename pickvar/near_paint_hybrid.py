"""Review-only V1-first, V2 fallback, same-frame mixed stripe refinement."""
import cv2
import numpy as np
from .court import CourtHomography,COURT_W,COURT_L,NVZ_Y0
from .near_paint import fit_line,experimental_snapshot
from .near_paint_local import refine_local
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



def hybrid_snapshot(frame,projection):
    v1,d1=experimental_snapshot(frame,projection)
    if v1 is not None:
        return v1,dict(d1,method="V1")
    if projection is None:
        return None,dict(d1,method="FAILED")
    v2,d2=refine_local(frame,projection)
    if v2 is not None:
        return v2,dict(d2,method="V2",v1_failed=d1.get("failed"))
    mixed,dm=recover(frame,projection,d2)
    if mixed is not None:
        return mixed,dict(dm,method="MIXED",v1_failed=d1.get("failed"),v2_failed=d2.get("failed"))
    return None,dict(dm,method="FAILED",v1_failed=d1.get("failed"),v2_failed=d2.get("failed"),v2_detail=d2)
