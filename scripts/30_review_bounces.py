"""Manually review true bounce events on original video frames, without AI or MP4 export."""
import argparse
import json
import math
from pathlib import Path
from collections import OrderedDict
import cv2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",required=True,type=Path)
    p.add_argument("--start-frame",type=int,default=0,help="First frame of the reviewed interval (absolute index)")
    p.add_argument("--max-frames",type=int,default=600,help="Number of frames from --start-frame; 0=remaining video")
    p.add_argument("--start-at",type=int,default=None,help="Initial displayed frame; does not change the reviewed interval")
    p.add_argument("--output",type=Path,default=Path("outputs/bounce_review/validation_first600.json"))
    a=p.parse_args()
    if a.max_frames<0 or a.start_frame<0:p.error("Frame limits must be nonnegative")
    video=a.video.expanduser().resolve()
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release();raise SystemExit("Cannot open source video")
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps=cap.get(cv2.CAP_PROP_FPS) or 30.
    if not math.isfinite(fps) or fps<=0:fps=30.
    limit=min(total,a.start_frame+a.max_frames) if a.max_frames else total
    if limit<=a.start_frame:
        cap.release();raise SystemExit("No readable frame count")
    ok,frame=cap.read()
    if not ok:
        cap.release();raise SystemExit("Cannot read initial frame")
    h,w=frame.shape[:2]
    scale=min(1.,1200/w,680/h)
    dw,dh=max(1,round(w*scale)),max(1,round(h*scale))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    metadata=dict(video=str(video),video_bytes=video.stat().st_size,
                  total_frames=total,width=w,height=h,nominal_fps=fps,
                  review_start=a.start_frame,review_end=limit-1)
    marks={}
    complete=False
    if a.output.exists():
        old=json.loads(a.output.read_text(encoding="utf-8"))
        if any(old.get(k)!=v for k,v in metadata.items()):
            cap.release();raise SystemExit("Existing review belongs to another video/range; select a different --output")
        marks={int(e["frame"]):e for e in old["events"]}
        complete=bool(old.get("review_complete",False))
        print(f"Loaded {len(marks)} existing marks; use X to remove a mark.",flush=True)

    def save():
        data=dict(metadata,review_complete=complete,events=[marks[k] for k in sorted(marks)])
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
        tmp.replace(a.output)

    if a.start_at is None:a.start_at=a.start_frame
    if not a.start_frame<=a.start_at<limit:
        cap.release();p.error("--start-at outside review interval")
    # Avoid random decoder seeking: frame numbering must match sequential
    # inference/audit even on videos with irregular timestamps or keyframes.
    cache=OrderedDict([(0,frame)])
    decoded=0
    def read_frame(target):
        nonlocal cap,decoded
        if target in cache:
            return cache[target]
        if target<=decoded:
            cap.release();cap=cv2.VideoCapture(str(video));decoded=-1;cache.clear()
            if not cap.isOpened():raise RuntimeError("Cannot reopen source video")
        while decoded<target:
            ok,new=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode source frame {decoded+1}")
            decoded+=1;cache[decoded]=new
            if len(cache)>32:cache.popitem(last=False)
        return cache[target]
    f=a.start_at;frame=read_frame(f);paused=True;dirty=False
    win="Manual bounce review"
    def mark(kind,xy=None):
        nonlocal complete,dirty
        marks[f]=dict(frame=f,kind=kind,image_xy=xy)
        complete=False;dirty=True
        save()
    def mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN and paused and 0<=x<dw and 0<=y<dh:
            mark("bounce",[round(x*w/dw,2),round(y*h/dh,2)])
    cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win,mouse)
    print("Space play/pause (0.5x) | A/D previous/next frame | left-click floor contact while paused",flush=True)
    print("B true bounce, point unclear | U uncertain event | X remove | C at last frame: certify entire interval reviewed | Q quit",flush=True)
    try:
        while True:
            image=cv2.resize(frame,(dw,dh)) if (dw,dh)!=(w,h) else frame.copy()
            e=marks.get(f)
            if e and e.get("image_xy") is not None:
                x,y=e["image_xy"];px,py=round(x*dw/w),round(y*dh/h)
                cv2.drawMarker(image,(px,py),(0,255,255),cv2.MARKER_CROSS,18,2)
            label=f"Frame {f}/{limit-1} (start {a.start_frame}) | {'PAUSED' if paused else 'PLAY 0.5x'} | marks {len(marks)}"
            if e:label+=" | "+e["kind"]
            if complete:label+=" | COMPLETE"
            cv2.putText(image,label,(10,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(image,label,(10,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(win,image)
            key=cv2.waitKey(40 if paused else max(1,round(2000/fps))) & 255
            if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
            if key==32:paused=not paused
            if paused and key in (ord("b"),ord("B")):mark("bounce")
            if paused and key in (ord("u"),ord("U")):mark("uncertain")
            if paused and key in (ord("x"),ord("X")) and f in marks:
                del marks[f];complete=False;dirty=True;save()
            if key in (ord("c"),ord("C")):
                if f==limit-1:
                    complete=True;save();print("Review marked complete.",flush=True)
                else:print("C only works at last frame, after reviewing the entire range.",flush=True)
            target=f
            if key in (ord("a"),ord("A")):paused=True;target=max(a.start_frame,f-1)
            elif key in (ord("d"),ord("D")):paused=True;target=min(limit-1,f+1)
            elif not paused:target=min(limit-1,f+1)
            if target!=f:
                frame=read_frame(target);f=target
            if f==limit-1:paused=True
    finally:
        cap.release()
        cv2.destroyAllWindows()
        save()
    print(f"Review complete: {complete} | true bounces: {sum(e['kind']=='bounce' for e in marks.values())} | uncertain: {sum(e['kind']=='uncertain' for e in marks.values())}")
    print("Frame labels:",[(k,marks[k]["kind"]) for k in sorted(marks)])
    print("Saved:",a.output)
    print("No model inference or video export. Unreviewed intervals are not negatives.")


if __name__=="__main__":main()
