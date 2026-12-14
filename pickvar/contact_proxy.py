"""Review-only ball bottom proxies, preserving bounce event coordinates."""
import math
import cv2
import numpy as np

def boxes_at(detector,image):
    def predict(im,imgsz,offset=(0,0)):
        kw=dict(imgsz=imgsz,conf=detector.conf,verbose=False,max_det=10,classes=detector.classes)
        if detector.device is not None:kw["device"]=detector.device
        if detector.half:kw["half"]=True
        r=detector.model.predict(im,**kw)[0]
        out=[]
        for b in r.boxes:
            x1,y1,x2,y2=map(float,b.xyxy[0].tolist())
            # Reject crop-clipped boxes; their apparent height is unreliable.
            clipped=min(x1,y1)<1 or x2>=im.shape[1]-1 or y2>=im.shape[0]-1
            x1+=offset[0];x2+=offset[0];y1+=offset[1];y2+=offset[1]
            out.append(dict(box=[x1,y1,x2,y2],center=[(x1+x2)/2,(y1+y2)/2],
                            conf=float(b.conf[0]),clipped=bool(clipped),
                            origin="full" if offset==(0,0) and im.shape[:2]==image.shape[:2] else "tile"))
        return out
    full=predict(image,detector.imgsz)
    all_boxes=list(full)
    if detector.tiles_enabled and max((b["conf"] for b in full),default=0.)<detector.tile_trigger_conf:
        h,w=image.shape[:2]
        tw=min(w,max(32,round(w*(.5+detector.tile_overlap/2))))
        th=min(h,max(32,round(h*(.5+detector.tile_overlap/2))))
        for x,y in sorted(set((x,y) for x in (0,w-tw) for y in (0,h-th))):
            all_boxes.extend(predict(image[y:y+th,x:x+tw],detector.tile_imgsz,(x,y)))
    return all_boxes


def estimate_bottom(event,measured,boxes,scale):
    row=dict(frame=int(event["frame"]),source=event["source"],
             candidate_image_xy=event.get("image_xy"),contact_image_xy=None,
             method="bbox_bottom",review_only=True,verdict="UNKNOWN")
    if measured is None or measured.get("state")!="det" or event.get("image_xy") is None:
        return dict(row,status="no_measured_center")
    center=[measured["x"],measured["y"]]
    if math.dist(center,event["image_xy"])>10*scale:
        return dict(row,status="proposal_track_mismatch")
    options=[]
    for b in boxes:
        if b["clipped"]:continue
        d=math.dist(center,b["center"]);dc=abs(measured["conf"]-b["conf"])
        if d<=max(1.5,2*scale) and dc<=.03:options.append((dc,d,b))
    if not options:return dict(row,status="no_matching_box")
    options.sort(key=lambda q:(q[0],q[1]))
    b=options[0][2];x1,y1,x2,y2=b["box"];w=x2-x1;h=y2-y1
    if min(w,h)<=0 or max(w,h)/min(w,h)>1.8:
        return dict(row,status="elongated_or_invalid_box")
    if any(abs((q[2]["box"][3]-q[2]["box"][1])-h)>max(2.,h*.35) for q in options[1:]):
        # Several neural boxes can agree on object identity/center but differ
        # in size. Preserve their bounded contact region, not a guessed size.
        valid=[q[2] for q in options if min(q[2]["box"][2]-q[2]["box"][0],q[2]["box"][3]-q[2]["box"][1])>0
               and max(q[2]["box"][2]-q[2]["box"][0],q[2]["box"][3]-q[2]["box"][1])/
                   min(q[2]["box"][2]-q[2]["box"][0],q[2]["box"][3]-q[2]["box"][1])<=1.8]
        if len(valid)!=len(options):return dict(row,status="ambiguous_box_size")
        bottoms=np.asarray([[q["center"][0],q["box"][3]] for q in valid],float)
        low,high=bottoms.min(axis=0),bottoms.max(axis=0);point=(low+high)/2
        margin=float(np.linalg.norm((high-low)/2)+scale)
        return dict(row,status="bounded_proxy",method="bounded_bbox_bottom",contact_image_xy=point.tolist(),
                    contact_bounds_px=[low.tolist(),high.tolist()],extra_margin_px=margin,
                    bbox_options=[q["box"] for q in valid],measured_center=center,
                    contact_frame=int(event["frame"]),estimated=True)
    return dict(row,status="proxy",contact_image_xy=[b["center"][0],y2],
                bbox=b["box"],bbox_conf=b["conf"],bbox_origin=b["origin"],
                measured_center=center,contact_frame=int(event["frame"]),
                timing_offset_frames=float(event.get("frame_exact",event["frame"]))-int(event["frame"]))


def fitted_support(event,track,spans,fps,scale,*,diagnostics=None,weak_floor=None,anchor_conf=.10):
    """Recover only a retained fitted floor proposal with measured legs."""
    def blocked(reason):
        if diagnostics is not None:diagnostics["reason"]=reason
        return None
    if event.get("marker_only"):return blocked("review_marker_only")
    if event.get("source") not in ("fitted_side_floor","timed_gap_floor","occluded_gap_floor","measured_rally_floor","short_exit_floor") or event.get("proposal_status")!="retained":return blocked("not_retained_fit")
    if event.get("original_ground_evidence")!="measured_flight_break":return blocked("missing_flight_evidence")
    fit=event.get("measured_fit")
    if not fit:return blocked("missing_fit_metadata")
    f=float(event["frame_exact"]);center=np.asarray(fit["center_image_xy"],float)
    target=np.asarray(event["image_xy"],float)
    if center.shape!=(2,) or target.shape!=(2,) or not np.isfinite(center).all() or not np.isfinite(target).all():return blocked("invalid_fit_center")
    exact=float(fit["contact_frame"])
    if not math.isfinite(exact) or abs(exact-f)>.75 or math.dist(center,target)>2*scale:return blocked("fit_event_mismatch")
    fs=fit["support_frames"];left,right=fit["bracket_frames"]
    if len(fs)<4 or sorted(set(fs))!=fs or left not in fs or right not in fs:return blocked("invalid_fit_support")
    split=fs.index(right)
    if split<2 or len(fs)-split<2 or fs[split-1]!=left:return blocked("invalid_fit_support")
    if event.get("source")=="short_exit_floor" and (split<4 or len(fs)-split!=2 or not event.get("short_exit_estimate")):
        return blocked("invalid_short_exit_support")
    occluded=event.get("source")=="occluded_gap_floor"
    limit=min(10,max(3,round(fps*.30))) if occluded else min(4,max(2,round(fps*.12)))
    if not left<exact<right or right-left>limit:return blocked("bracket_frame_gap")
    if any(k not in track for k in fs):return blocked("missing_or_split_track")
    if occluded:
        if split<3 or len(fs)-split<3:return blocked("invalid_fit_support")
        if (len({track[k].get("seg") for k in fs[:split]})!=1 or
                len({track[k].get("seg") for k in fs[split:]})!=1 or
                len({track[k].get("geometry_epoch",0) for k in fs})!=1):return blocked("missing_or_split_track")
        if any(track.get(k,{}).get("state")=="det" for k in range(left+1,right)):return blocked("measured_inside_occlusion")
    elif len({track[k].get("seg") for k in fs})!=1:return blocked("missing_or_split_track")
    if not any(s["start"]<=fs[0] and fs[-1]<=s["end"] and s.get("scene_id")==event.get("scene_id") for s in spans):return blocked("scene_mismatch")
    from .bounce_gap import support_confidence_tier
    tier=support_confidence_tier([track[k] for k in fs[:split]],[track[k] for k in fs[split:]],weak_floor,anchor_conf)
    if tier is None:return blocked("weak_support_confidence")
    times=[float(track[k].get("t",k/fps)) for k in fs]
    if not np.isfinite(times).all() or min(np.diff(times))<=0:return blocked("support_time_gap")
    gaps=np.diff(times)
    if occluded:
        if gaps[split-1]>.30 or max(np.delete(gaps,split-1))>.15:return blocked("support_time_gap")
    elif max(gaps)>.15:return blocked("support_time_gap")
    residual=float(fit["fit_residual_px"]);mismatch=float(fit["leg_mismatch_px"])
    if not all(math.isfinite(v) and 0<=v<=2.5*scale for v in (residual,mismatch)):return blocked("fit_residual_or_mismatch")
    return dict(fit,support_tier=tier) if tier=="box_recheck_required" else fit


def fitted_bottom(event,fit,track,cache,scale):
    """Use observed box sizes either side of the fitted contact, not a
    fabricated detection. The extra margin is illustrative, not calibrated."""
    if fit is None:return None
    left,right=fit["bracket_frames"]
    weak=fit.get("support_tier")=="box_recheck_required"
    offsets={}
    for f in (fit["support_frames"] if weak else (left,right)):
        p=track[f]
        sample=dict(frame=f,source=event["source"],image_xy=[p["x"],p["y"]])
        q=estimate_bottom(sample,p,cache.get(f,[]),scale)
        if q["status"]!="proxy":return None
        x1,y1,x2,y2=q["bbox"]
        offsets[f]=(y2-y1)/2
    lo,hi=min(offsets.values()),max(offsets.values())
    if lo<=0 or hi/lo>1.5:return None
    exact=float(fit["contact_frame"])
    alpha=(exact-left)/(right-left)
    radius=offsets[left]*(1-alpha)+offsets[right]*alpha
    center=fit["center_image_xy"]
    point=[float(center[0]),float(center[1]+radius)]
    margin=float(hi+(hi-lo)+fit["fit_residual_px"]+fit["leg_mismatch_px"]*.5+scale)
    if fit.get("occlusion_margin_px") is not None:
        extra=float(fit["occlusion_margin_px"])
        if not math.isfinite(extra) or extra<0:return None
        margin+=extra
    if weak:margin+=hi+scale
    return dict(status="fitted_proxy",method="bracketed_bbox_fitted_bottom",contact_image_xy=point,
                fit_support_frames=fit["support_frames"],bracket_frames=[left,right],
                contact_frame=exact,extra_margin_px=margin,estimated=True,
                support_tier=fit.get("support_tier","strong"))


def estimate_contacts(video,events,ball,detector,width,height,check=None,*,fps=None,spans=None,recover_fitted=False,weak_floor=None,anchor_conf=.10):
    check=check or (lambda:None)
    scale=max(width,height)/1280.
    track={int(b["f"]):b for b in ball if b.get("state")=="det"}
    wanted={int(e["frame"]) for e in events if int(e["frame"]) in track}
    recover={};recovery_diagnostics={}
    if recover_fitted:
        if fps is None or fps<=0 or spans is None:raise ValueError("Fitted contact requires fps and scene spans")
        for e in events:
            if int(e["frame"]) in track and not (e.get("measured_fit") or {}).get("subframe_proxy"):continue
            detail={}
            fit=fitted_support(e,track,spans,fps,scale,diagnostics=detail,weak_floor=weak_floor,anchor_conf=anchor_conf)
            recovery_diagnostics[(int(e["frame"]),e["source"])]=detail
            if fit is not None:
                recover[(int(e["frame"]),e["source"])]=fit
                wanted.update(fit["support_frames"] if fit.get("support_tier")=="box_recheck_required" else fit["bracket_frames"])
    cache={}
    if wanted:
        cap=cv2.VideoCapture(str(video))
        if not cap.isOpened():raise RuntimeError("Cannot open contact video")
        try:
            for f in range(max(wanted)+1):
                check()
                ok,image=cap.read()
                if not ok:raise RuntimeError(f"Cannot decode contact frame {f}")
                if f not in wanted:continue
                if image.shape[:2]!=(height,width):raise RuntimeError("Contact video dimensions changed")
                cache[f]=boxes_at(detector,image)
                crop=track[f].get("crop_box")
                if crop is not None:
                    cache[f].append(crop)
        finally:cap.release()
    rows=[]
    for e in events:
        f=int(e["frame"])
        row=estimate_bottom(e,track.get(f),cache.get(f,[]),scale)
        if row["status"]=="proposal_track_mismatch" and (e.get("measured_fit") or {}).get("subframe_proxy"):
            row["status"]="no_measured_center"
        if row["status"]=="no_measured_center" and recover_fitted and e["source"] in ("fitted_side_floor","timed_gap_floor","occluded_gap_floor","measured_rally_floor","short_exit_floor"):
            fit=recover.get((f,e["source"]))
            restored=fitted_bottom(e,fit,track,cache,scale)
            if restored is not None:
                x,y=restored["contact_image_xy"]
                if 0<=x<width and 0<=y<height:row.update(restored)
            if row["status"]=="no_measured_center":
                row["recovery_reason"]=recovery_diagnostics.get((f,e["source"]),{}).get("reason","fit_support_unavailable") if fit is None else "bracket_bbox_unavailable"
        rows.append(row)
    return dict(method="bbox_bottom",review_only=True,inference_frames=len(wanted),rows=rows,
                note="Integer-frame bbox bottom is a proxy, not confirmed physical ground contact or IN/OUT.")
