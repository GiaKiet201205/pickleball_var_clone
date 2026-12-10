"""Zone audit of already scored bounce candidates, without new inference.
Missed/unmatched frames are supplied from the frozen V7 scoring output.
Classify true contacts by manual location, false proposals by apparent
location; unknown physical locations must stay unknown.
"""
import argparse
import json
from pathlib import Path
from importlib import import_module
import cv2
import numpy as np

low=import_module("38_compare_low_bounces")
sparse=low.sparse
short=low.short
KEYS={ord("1"):"near",ord("2"):"far_kitchen",ord("3"):"far_other",
      ord("4"):"excluded",ord("6"):"unknown"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--review",required=True,type=Path)
    p.add_argument("--missed",nargs="+",required=True,type=int)
    p.add_argument("--unmatched",nargs="+",required=True,type=int)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    if a.output.resolve() in (a.review.resolve(),a.report.resolve()):
        p.error("Use a new output")
    report=json.loads(a.report.read_text());review=json.loads(a.review.read_text())
    video=Path(report["video"]).expanduser().resolve()
    run=report["pipeline"]["unfiltered"];meta=run["meta"]
    w,h=int(meta["width"]),int(meta["height"]);scale=max(w,h)/1280.
    if not review.get("review_complete"):raise SystemExit("Complete review first")
    if (Path(review["video"]).resolve()!=video or review["video_bytes"]!=video.stat().st_size
        or (review["width"],review["height"])!=(w,h)):raise SystemExit("Source mismatch")
    lo,hi=review["review_start"],review["review_end"]
    marks=[e for e in review["events"] if e["kind"]=="bounce"]
    if not set(a.missed)<={e["frame"] for e in marks}:raise SystemExit("Invalid missed frame")
    raw={int(e["frame"]):e["candidates"] for e in report["per_frame"]}
    track={int(e["f"]):e for e in run["ball"]}
    spans=meta.get("analysis_spans") or [dict(start=lo,end=hi)]
    spans=[dict(start=max(lo,int(s["start"])),end=min(hi,int(s["end"])))
           for s in spans if int(s["end"])>=lo and int(s["start"])<=hi]
    base=[e for e in run["events"] if e["type"]=="bounce" and lo<=e["frame"]<=hi
          and e.get("ground_contact") in ("confirmed","estimated")]
    merged=sparse.merge(base,short.proposals(raw,spans,.15,1.5*scale,45*scale),scale)
    merged=sparse.merge(merged,sparse.sparse_proposals(raw,spans,8,scale),scale)
    merged=sparse.merge(merged,low.low_proposals(track,spans,scale,min_drop=.65),scale)
    jobs=[dict(frame=e["frame"],kind="FN" if e["frame"] in a.missed else "TP",
               image_xy=e.get("image_xy"),source="manual") for e in marks]
    for f in a.unmatched:
        candidates=[e for e in merged if e["frame"]==f]
        if len(candidates)!=1:raise SystemExit(f"Expected exactly one proposal at {f}; found {len(candidates)}")
        e=candidates[0]
        jobs.append(dict(frame=f,kind="FP",image_xy=e.get("image_xy"),source=e.get("source","short_turn")))
    jobs.sort(key=lambda e:(e["frame"],e["kind"]))
    identity=dict(video=str(video),video_bytes=video.stat().st_size,jobs=jobs)
    zones={}
    if a.output.exists():
        old=json.loads(a.output.read_text())
        if any(old.get(k)!=v for k,v in identity.items()):raise SystemExit("Use new output for changed inputs")
        zones={int(k):v for k,v in old["zones"].items()}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(dict(identity,zones=zones),indent=2))
        tmp.replace(a.output)
    wanted={f for e in jobs for f in range(max(lo,e["frame"]-5),min(hi,e["frame"]+5)+1)}
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit("Cannot open video")
    factor=min(1.,1200/w,640/h);dw,dh=round(w*factor),round(h*factor)
    cache={}
    try:
        for f in range(max(wanted)+1):
            ok,img=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            if f in wanted:
                if img.shape[:2]!=(h,w):raise RuntimeError("Dimensions mismatch")
                img=cv2.resize(img,(dw,dh)) if (dw,dh)!=(w,h) else img
                ok,enc=cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,95])
                if not ok:raise RuntimeError("Cannot cache frame")
                cache[f]=enc
    finally:cap.release()
    i=next((j for j in range(len(jobs)) if j not in zones),0)
    offset=0;win="Bounce zone audit"
    cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE)
    print("1 near half/runoff | 2 far kitchen | 3 far other | 4 excluded/replay | 6 unknown")
    print("J/K adjacent frames | R original | A/D samples | Q save/quit. No new contact labels.",flush=True)
    try:
        while True:
            e=jobs[i];f=e["frame"];k=f+offset
            img=cv2.imdecode(cache[k],cv2.IMREAD_COLOR)
            if offset==0 and e["image_xy"] is not None:
                x,y=e["image_xy"]
                cv2.drawMarker(img,(round(x*dw/w),round(y*dh/h)),(0,255,255),cv2.MARKER_CROSS,18,2)
            panel=np.zeros((dh+76,dw,3),np.uint8);panel[:dh]=img
            lines=[f"{i+1}/{len(jobs)} | frame {f} (view {k}) | {e['kind']} | {e['source']} | {zones.get(i,'unclassified')}",
                   "1 Near | 2 Far kitchen | 3 Far other | 4 Excluded/replay | 6 Unknown",
                   "J/K context | R original | A/D sample | Q quit | marked "+str(len(zones))]
            for j,line in enumerate(lines):
                cv2.putText(panel,line,(8,dh+18+j*23),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(win,panel)
            key=cv2.waitKey(40)&255
            if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
            if key in KEYS:
                zones[i]=KEYS[key];save();i=min(len(jobs)-1,i+1);offset=0
            elif key in (ord("a"),ord("A")):i=max(0,i-1);offset=0
            elif key in (ord("d"),ord("D")):i=min(len(jobs)-1,i+1);offset=0
            elif key in (ord("j"),ord("J")) and offset>-5 and k-1 in cache:offset-=1
            elif key in (ord("k"),ord("K")) and offset<5 and k+1 in cache:offset+=1
            elif key in (ord("r"),ord("R")):offset=0
    finally:cv2.destroyAllWindows();save()
    print(f"Classified {len(zones)}/{len(jobs)}")
    for z in ("near","far_kitchen","far_other","priority","excluded","unknown"):
        selected=[e for i,e in enumerate(jobs) if zones.get(i)==z or
                  (z=="priority" and zones.get(i) in ("near","far_kitchen"))]
        c={k:sum(e["kind"]==k for e in selected) for k in ("TP","FP","FN")}
        print(z,c,[(e["frame"],e["kind"]) for e in selected])
        if z not in ("excluded","unknown"):
            def ratio(x,y):return f"{100*x/y:.1f}%" if y else "N/A"
            print("  Recall:",ratio(c["TP"],c["TP"]+c["FN"]),
                  "| Precision on classifiable candidates:",ratio(c["TP"],c["TP"]+c["FP"]))
    print("Unknown and excluded rows are reported separately. No new scoring matches or inference.")
    print("Saved:",a.output)


if __name__=="__main__":main()
