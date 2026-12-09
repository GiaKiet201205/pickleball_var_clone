"""Inspect unmatched bounce proposals on sequential original frames.

Uses saved detections and the experimental short/sparse proposal functions.
No inference, label modifications, or video export.
"""
import argparse
import json
from pathlib import Path
from importlib import import_module
import cv2

sparse=import_module("35_compare_sparse_bounces")
short=sparse.short


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--review",type=Path,required=True)
    p.add_argument("--radius",type=int,default=5)
    a=p.parse_args()
    if not 1<=a.radius<=10:p.error("Radius must be 1-10")
    report=json.loads(a.report.read_text())
    review=json.loads(a.review.read_text())
    video=Path(report["video"]).expanduser().resolve()
    if not review.get("review_complete"):raise SystemExit("Complete review first")
    if video!=Path(review["video"]).expanduser().resolve() or video.stat().st_size!=review["video_bytes"]:
        raise SystemExit("Video differs from review")
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    w,h=int(meta["width"]),int(meta["height"])
    if (w,h)!=(review["width"],review["height"]):raise SystemExit("Dimensions differ")
    lo,hi=review["review_start"],review["review_end"]
    raw={int(p["frame"]):p["candidates"] for p in report["per_frame"]}
    track={int(p["f"]):p for p in run["ball"]}
    if not all(f in raw for f in range(lo,hi+1)):raise SystemExit("Review outside cached report")
    spans=meta.get("analysis_spans") or [dict(start=lo,end=hi)]
    spans=[dict(start=max(lo,int(s["start"])),end=min(hi,int(s["end"]))) for s in spans
           if int(s["end"])>=lo and int(s["start"])<=hi]
    marks=[e for e in review["events"] if e["kind"]=="bounce"]
    uncertain=[e["frame"] for e in review["events"] if e["kind"]=="uncertain"]
    scale=max(w,h)/1280.
    base=[e for e in run["events"] if e["type"]=="bounce" and lo<=e["frame"]<=hi
          and e.get("ground_contact") in ("confirmed","estimated")]
    turns=short.proposals(raw,spans,.15,1.5*scale,45*scale)
    extra=sparse.sparse_proposals(raw,spans,8,scale)
    combined=sparse.merge(sparse.merge(base,turns,scale),extra,scale)
    matched,_,_=short.evaluate(combined,marks,uncertain,3,15*scale)
    used={id(e) for e,d in matched.values()}
    false=[e for e in combined if id(e) not in used and
           not any(abs(e["frame"]-u)<=3 for u in uncertain)]
    if not false:print("No unmatched proposals");return
    if len(false)>20:raise SystemExit("Too many unmatched proposals; use a shorter review")
    windows=[list(range(max(lo,e["frame"]-a.radius),min(hi,e["frame"]+a.radius)+1)) for e in false]
    wanted={f for window in windows for f in window}
    cap=cv2.VideoCapture(str(video));cache={}
    if not cap.isOpened():raise SystemExit("Cannot open video")
    try:
        for f in range(max(wanted)+1):
            ok,image=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode frame {f}")
            if f in wanted:
                if image.shape[:2]!=(h,w):raise RuntimeError("Frame dimensions changed")
                cache[f]=image
    finally:cap.release()
    print("Unmatched proposals:",[(e["frame"],e.get("source"),e.get("image_xy")) for e in false])
    print("N/P next/previous proposal | A/D step within window | V toggle overlays | R center frame | Q quit",flush=True)
    i=0;f=false[i]["frame"];overlay=True
    win="Unmatched bounce audit"
    cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE)
    display_scale=min(1.,1200/w,680/h)
    dw,dh=max(1,round(w*display_scale)),max(1,round(h*display_scale))
    try:
        while True:
            e=false[i];image=cache[f].copy()
            if overlay:
                for x,y,c in raw.get(f,[]):
                    cv2.circle(image,(round(x),round(y)),7,(0,255,255),1)
                point=track.get(f)
                if point:cv2.circle(image,(round(point["x"]),round(point["y"])),12,(0,255,0),2)
                if f==e["frame"] and e.get("image_xy") is not None:
                    cv2.drawMarker(image,tuple(map(round,e["image_xy"])),(0,0,255),cv2.MARKER_CROSS,24,2)
                for mark in marks:
                    if mark["frame"]==f and mark.get("image_xy") is not None:
                        cv2.drawMarker(image,tuple(map(round,mark["image_xy"])),(255,255,0),cv2.MARKER_CROSS,24,2)
            if (dw,dh)!=(w,h):image=cv2.resize(image,(dw,dh))
            label=f"{i+1}/{len(false)} | frame {f} | proposal {e['frame']} | {e.get('source','short turn')}"
            cv2.putText(image,label,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(image,label,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(win,image)
            k=cv2.waitKey(40)&255
            if k in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
            if k in (ord("n"),ord("N")):i=min(len(false)-1,i+1);f=false[i]["frame"]
            if k in (ord("p"),ord("P")):i=max(0,i-1);f=false[i]["frame"]
            if k in (ord("a"),ord("A")):f=max(windows[i][0],f-1)
            if k in (ord("d"),ord("D")):f=min(windows[i][-1],f+1)
            if k in (ord("r"),ord("R")):f=false[i]["frame"]
            if k in (ord("v"),ord("V")):overlay=not overlay
    finally:cv2.destroyAllWindows()
    print("Review only; no label or production changes.")


if __name__=="__main__":main()
