"""Review actual ball centers around selected contacts, using sequential source decoding.

No inference, video export, or changes to contact labels. A center label is
not a floor-contact label. Explicitly distinguish invisible and uncertain.
"""
import argparse
import json
import math
from pathlib import Path
import cv2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--review",type=Path,required=True)
    p.add_argument("--frames",nargs="+",type=int,default=[449,506,550])
    p.add_argument("--radius",type=int,default=5)
    p.add_argument("--output",type=Path,default=Path("outputs/bounce_review/ball_center_audit.json"))
    a=p.parse_args()
    if not 0<=a.radius<=10:p.error("--radius must be between 0 and 10")
    if len(a.frames)>10:p.error("Review at most ten windows per session")
    r=json.loads(a.report.read_text())
    review=json.loads(a.review.read_text())
    video=Path(r["video"]).expanduser().resolve()
    if video!=Path(review["video"]).expanduser().resolve() or video.stat().st_size!=review["video_bytes"]:
        raise SystemExit("Video differs from manual review")
    contacts={int(e["frame"]):e for e in review["events"] if e["kind"]=="bounce"}
    if any(f not in contacts for f in a.frames):p.error("Selected frames must be labeled bounce frames")
    meta=r["pipeline"]["unfiltered"]["meta"]
    w,h=int(meta["width"]),int(meta["height"])
    if (w,h)!=(review["width"],review["height"]):raise SystemExit("Dimensions mismatch")
    raw={int(p["frame"]):p["candidates"] for p in r["per_frame"]}
    track={int(p["f"]):p for p in r["pipeline"]["unfiltered"]["ball"]}
    wanted=sorted({f for c in a.frames for f in range(c-a.radius,c+a.radius+1)
                   if 0<=f<review["total_frames"] and f in raw})
    if not wanted:raise SystemExit("No requested frames")
    # Decode sequentially to avoid inaccurate keyframe seeking. Hold only
    # the small requested windows in memory (not the entire video).
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit("Cannot open video")
    cache={};requested=set(wanted)
    try:
        for f in range(wanted[-1]+1):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode source frame {f}")
            if f in requested:
                if image.shape[:2]!=(h,w):raise RuntimeError("Source dimensions changed")
                cache[f]=image
    finally:cap.release()
    identity=dict(video=str(video),video_bytes=review["video_bytes"],width=w,height=h,
                  frames=wanted,contact_frames=sorted(set(a.frames)))
    marks={}
    if a.output.exists():
        old=json.loads(a.output.read_text())
        if any(old.get(k)!=v for k,v in identity.items()):
            raise SystemExit("Existing audit differs; use another --output")
        marks={e["frame"]:e for e in old["labels"]}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        data=dict(identity,labels=[marks[f] for f in sorted(marks)])
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(data,indent=2))
        tmp.replace(a.output)
    idx=next((i for i,f in enumerate(wanted) if f not in marks),0)
    overlay=False
    scale=min(1.,1200/w,680/h)
    dw,dh=max(1,round(w*scale)),max(1,round(h*scale))
    win="Ball center audit"
    def mark(kind,xy=None):
        f=wanted[idx]
        marks[f]=dict(frame=f,kind=kind,image_xy=xy)
        save()
    def mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN and 0<=x<dw and 0<=y<dh:
            mark("visible",[round(x*w/dw,2),round(y*h/dh,2)])
    cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win,mouse)
    print("Click actual BALL CENTER | N not visible | U uncertain | D/A next/prev | V toggle AI/contact overlays | Q save/quit",flush=True)
    print("Do not guess center when hidden. Original sequential frames; overlays OFF by default.",flush=True)
    try:
        while True:
            f=wanted[idx]
            image=cache[f].copy()
            if overlay:
                for x,y,c in raw.get(f,[]):
                    cv2.circle(image,(round(x),round(y)),8,(0,255,255),1)
                point=track.get(f)
                if point:cv2.circle(image,(round(point["x"]),round(point["y"])),12,(0,255,0),2)
                xy=contacts.get(f,{}).get("image_xy")
                if xy is not None:cv2.drawMarker(image,tuple(map(round,xy)),(0,0,255),cv2.MARKER_CROSS,22,2)
            label=marks.get(f,{})
            if label.get("kind")=="visible":
                cv2.drawMarker(image,tuple(map(round,label["image_xy"])),(255,255,0),cv2.MARKER_CROSS,12,1)
            image=cv2.resize(image,(dw,dh)) if (dw,dh)!=(w,h) else image
            text=f"{idx+1}/{len(wanted)} | frame {f} | {label.get('kind','unlabeled')} | {'CONTACT LABEL' if f in contacts else ''}"
            cv2.putText(image,text,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(image,text,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(win,image)
            key=cv2.waitKey(40)&255
            if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
            if key in (ord("n"),ord("N")):mark("invisible")
            if key in (ord("u"),ord("U")):mark("uncertain")
            if key in (ord("v"),ord("V")):overlay=not overlay
            if key in (ord("a"),ord("A")):idx=max(0,idx-1)
            if key in (ord("d"),ord("D")):idx=min(len(wanted)-1,idx+1)
    finally:
        cv2.destroyAllWindows()
        save()
    print(f"Reviewed {len(marks)}/{len(wanted)} frames; saved {a.output}")
    print("Distances to manually marked BALL CENTER (px); raw nearest and selected track")
    for f in wanted:
        e=marks.get(f,{})
        kind=e.get("kind","unlabeled")
        if kind!="visible":
            print(f"{f}: {kind} | raw={len(raw.get(f,[]))} | track={bool(track.get(f))}")
            continue
        xy=e["image_xy"]
        nearest=min(raw.get(f,[]),key=lambda q:math.dist(q[:2],xy),default=None)
        t=track.get(f)
        rd=f"{math.dist(nearest[:2],xy):.1f}@{nearest[2]:.3f}" if nearest is not None else "-"
        td=f"{math.dist([t['x'],t['y']],xy):.1f}:{t['state']}" if t else "-"
        cd=f" | floor-click distance={math.dist(xy,contacts[f]['image_xy']):.1f}" if f in contacts and contacts[f].get("image_xy") is not None else ""
        print(f"{f}: center={xy} | raw={rd} | track={td}{cd}")
    print("No inference, training, or MP4. Center audit does not change the bounce ground truth.")


if __name__=="__main__":main()
