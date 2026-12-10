"""Review-only ball bottom proxies, preserving bounce event coordinates."""
import math
import cv2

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
        return dict(row,status="ambiguous_box_size")
    return dict(row,status="proxy",contact_image_xy=[b["center"][0],y2],
                bbox=b["box"],bbox_conf=b["conf"],bbox_origin=b["origin"],
                measured_center=center,contact_frame=int(event["frame"]),
                timing_offset_frames=float(event.get("frame_exact",event["frame"]))-int(event["frame"]))


def estimate_contacts(video,events,ball,detector,width,height,check=None):
    check=check or (lambda:None)
    scale=max(width,height)/1280.
    track={int(b["f"]):b for b in ball if b.get("state")=="det"}
    wanted={int(e["frame"]) for e in events if int(e["frame"]) in track}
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
        finally:cap.release()
    rows=[estimate_bottom(e,track.get(int(e["frame"])),cache.get(int(e["frame"]),[]),scale) for e in events]
    return dict(method="bbox_bottom",review_only=True,inference_frames=len(wanted),rows=rows,
                note="Integer-frame bbox bottom is a proxy, not confirmed physical ground contact or IN/OUT.")
