"""Compare bbox-bottom proxies with cached contact proposals. Review only.
Run existing ball weights on retained candidate frames only, not all video frames.
"""
import argparse
import json
import math
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.config import load_config,resolve
from pickvar.detectors import BallDetector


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
    if max((b["conf"] for b in full),default=0.)<detector.tile_trigger_conf:
        h,w=image.shape[:2]
        tw=min(w,max(32,round(w*(.5+detector.tile_overlap/2))))
        th=min(h,max(32,round(h*(.5+detector.tile_overlap/2))))
        for x,y in sorted(set((x,y) for x in (0,w-tw) for y in (0,h-th))):
            all_boxes.extend(predict(image[y:y+th,x:x+tw],detector.tile_imgsz,(x,y)))
    return all_boxes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--audit",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",default=None)
    a=p.parse_args()
    report=json.loads(a.report.read_text());audit=json.loads(a.audit.read_text())
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    video=Path(report["video"]).expanduser().resolve()
    events=run["bounce_v81"]["retained"]
    labels={int(r["candidate_frame"]):r for r in audit["rows"]}
    track={int(b["f"]):b for b in run["ball"] if b.get("state")=="det"}
    scale=max(meta["width"],meta["height"])/1280.
    wanted={int(e["frame"]) for e in events}
    if not wanted:raise SystemExit("No retained proposals")
    ac=load_config()["analyze"]
    model=resolve(report["model"])
    if not model.is_file():raise SystemExit("Existing ball model not found")
    detector=BallDetector(model,ac["ball_imgsz"],ac["ball_conf"],a.device)
    detector.configure_ball_search(dict(ac,ball_tiles=True))
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit("Cannot open video")
    cache={}
    print("Ball bbox inference on",len(wanted),"candidate frames only",flush=True)
    try:
        for f in range(max(wanted)+1):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            if f not in wanted:continue
            if image.shape[:2]!=(meta["height"],meta["width"]):raise RuntimeError("Video dimensions changed")
            cache[f]=boxes_at(detector,image)
    finally:cap.release()
    rows=[]
    for e in events:
        f=int(e["frame"]);measured=track.get(f)
        label=labels.get(f,{});manual=label.get("manual_floor_click")
        pred=e.get("image_xy");row=dict(frame=f,source=e["source"],manual=manual,
                                        candidate=pred,verdict="UNKNOWN")
        if measured is None or pred is None:
            row.update(status="no_measured_center");rows.append(row);continue
        center=[measured["x"],measured["y"]]
        candidates=[]
        for b in cache[f]:
            if b["clipped"]:continue
            d=math.dist(center,b["center"]);conf_diff=abs(measured["conf"]-b["conf"])
            if d<=max(1.5,2*scale) and conf_diff<=.03:candidates.append((d,conf_diff,b))
        if not candidates:
            row.update(status="no_matching_box");rows.append(row);print("Frame",f,"no matching bbox");continue
        candidates.sort(key=lambda q:(q[1],q[0]))
        _,_,b=candidates[0]
        x1,y1,x2,y2=b["box"];w=x2-x1;h=y2-y1
        if min(w,h)<=0 or max(w,h)/min(w,h)>1.8:
            row.update(status="elongated_or_invalid_box",box=b["box"]);rows.append(row);print("Frame",f,"elongated/invalid bbox");continue
        if any(abs((q[2]["box"][3]-q[2]["box"][1])-h)>max(2.,h*.35) for q in candidates[1:]):
            row.update(status="ambiguous_box_size");rows.append(row);print("Frame",f,"ambiguous bbox");continue
        # At the integer event frame only. Using radius at a fractional event
        # is an approximation, not a calibrated projection of a 3D sphere.
        bottom=[b["center"][0],y2]
        shifted=[pred[0],pred[1]+h/2]
        row.update(status="proxy",bbox=b["box"],bbox_conf=b["conf"],bbox_origin=b["origin"],
                   width_px=round(w,3),height_px=round(h,3),vertical_radius_px=round(h/2,3),
                   measured_bbox_bottom=bottom,shifted_candidate=shifted)
        if manual is not None:
            row.update(original_error_px=round(math.dist(pred,manual),3),
                       bottom_error_px=round(math.dist(bottom,manual),3),
                       shifted_error_px=round(math.dist(shifted,manual),3))
        rows.append(row)
        print("Frame",f,"| bbox w/h:",round(w,2),round(h,2),"| radius:",round(h/2,2),
              "| original err:",row.get("original_error_px"),"| box bottom err:",row.get("bottom_error_px"),
              "| shifted err:",row.get("shifted_error_px"))
    paired=[r for r in rows if "shifted_error_px" in r]
    print("Statuses:",{s:sum(r["status"]==s for r in rows) for s in sorted({r["status"] for r in rows})})
    for key in ("original_error_px","bottom_error_px","shifted_error_px"):
        values=[r[key] for r in paired]
        if values:print(key,"n=",len(values),"mean=",round(float(np.mean(values)),3),"max=",round(max(values),3))
    out=dict(rows=rows,paired_count=len(paired),note="Bounding box bottom and shifted center are proxies, not validated physical contact. No automatic IN/OUT.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,indent=2))
    print(out["note"]);print("Saved:",a.output)

if __name__=="__main__":main()
