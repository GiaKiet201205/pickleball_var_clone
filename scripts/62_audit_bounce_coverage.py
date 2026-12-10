"""Audit true/missed/extra bounce candidates, cached tracking and manual coverage zones."""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from importlib import import_module
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
evaluate=import_module("32_compare_short_bounces").evaluate
ZONES={"1":"near_half","2":"far_kitchen","3":"far_other","4":"excluded","6":"uncertain"}
PRIORITY={"near_half","far_kitchen"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--review",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text());review=json.loads(a.review.read_text())
    run=r["pipeline"]["unfiltered"];meta=run["meta"]
    video=Path(r["video"]).expanduser().resolve()
    w,h=int(meta["width"]),int(meta["height"])
    if not review.get("review_complete"):raise SystemExit("Complete manual review first")
    if Path(review["video"]).resolve()!=video or review["video_bytes"]!=video.stat().st_size or (review["width"],review["height"])!=(w,h):
        raise SystemExit("Source mismatch")
    if a.output.resolve() in (a.review.resolve(),a.report.resolve()):raise SystemExit("Use a separate output")
    lo,hi=review["review_start"],review["review_end"]
    raw={int(p["frame"]):p["candidates"] for p in r["per_frame"]}
    track={int(p["f"]):p for p in run["ball"]}
    if any(f not in raw for f in range(lo,hi+1)):raise SystemExit("Review outside cache")
    marks=[e for e in review["events"] if e["kind"]=="bounce"]
    uncertain=[e["frame"] for e in review["events"] if e["kind"]=="uncertain"]
    events=[e for e in run["bounce_v81"]["retained"] if lo<=e["frame"]<=hi]
    scale=max(w,h)/1280.
    matched,fp,ignored=evaluate(events,marks,uncertain,3,15*scale)
    used={id(e) for e,_ in matched.values()}
    rows=[]
    for i,m in enumerate(marks):
        e,d=matched.get(i,(None,None))
        rows.append(dict(frame=m["frame"],kind="TP" if e else "FN",manual=m,candidate=e,match_distance_px=d))
    for e in events:
        if id(e) not in used and not any(abs(e["frame"]-u)<=3 for u in uncertain):
            rows.append(dict(frame=e["frame"],kind="FP",manual=None,candidate=e))
    rows.sort(key=lambda x:(x["frame"],x["kind"]))
    for row in rows:
        f=row["frame"];trace=[]
        for k in range(max(lo,f-4),min(hi,f+4)+1):
            t=track.get(k)
            trace.append(dict(frame=k,raw=raw[k],track=t))
        row["trace"]=trace
        print("Event",f,row["kind"],"| manual:",(row["manual"] or {}).get("image_xy"),
              "| candidate:",(row["candidate"] or {}).get("image_xy"),"| source:",(row["candidate"] or {}).get("source"),flush=True)
        if row["kind"]!="TP":
            for t in trace:
                b=t["track"]
                print(" ",t["frame"],"raw:",[[round(float(v),2) for v in c] for c in t["raw"]],
                      "track:",None if b is None else [round(b["x"],2),round(b["y"],2),b["state"],b.get("seg")],flush=True)
    print("Spatial/time matching:",dict(TP=len(matched),FP=fp,FN=len(marks)-len(matched),ignored=ignored),flush=True)
    if not rows:raise SystemExit("No events to review")
    context={k for row in rows for k in range(max(lo,row["frame"]-6),min(hi,row["frame"]+6)+1)}
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise SystemExit("Cannot open video")
    cache={};s=min(1.,1200/w,640/h);dw,dh=round(w*s),round(h*s)
    try:
        for f in range(max(context)+1):
            ok,im=cap.read()
            if not ok:raise RuntimeError(f"Cannot decode {f}")
            if f in context:
                if im.shape[:2]!=(h,w):raise RuntimeError("Dimension mismatch")
                ok,enc=cv2.imencode(".jpg",cv2.resize(im,(dw,dh)),[cv2.IMWRITE_JPEG_QUALITY,95])
                if not ok:raise RuntimeError("JPEG encode failed")
                cache[f]=enc
    finally:cap.release()
    i=0;k=rows[0]["frame"];overlay=False
    win="Bounce coverage audit";cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE)
    print("1 near half | 2 far kitchen | 3 far other | 4 excluded | 6 uncertain",flush=True)
    print("J/K context -/+ frame | R return | V toggle AI overlay | A/D event | Q save",flush=True)
    print("Classify actual contact location, not ball image height; for FP use apparent event location or 6.",flush=True)
    def save():
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(dict(video=str(video),rows=rows,review_only=True),indent=2))
    try:
        while True:
            row=rows[i];f=row["frame"];im=cv2.imdecode(cache[k],cv2.IMREAD_COLOR)
            def marker(xy,color):
                if xy is not None:cv2.drawMarker(im,(round(xy[0]*dw/w),round(xy[1]*dh/h)),color,cv2.MARKER_CROSS,13,1)
            if k==f and row["manual"]:marker(row["manual"].get("image_xy"),(0,255,255))
            if overlay:
                b=track.get(k)
                if b:marker([b["x"],b["y"]],(0,255,0))
                for c in raw[k]:cv2.circle(im,(round(c[0]*dw/w),round(c[1]*dh/h)),5,(255,120,0),1)
                e=row["candidate"]
                if e and k==e["frame"]:marker(e.get("image_xy"),(255,0,255))
            panel=np.zeros((dh+75,dw,3),np.uint8);panel[:dh]=im
            lines=[f"{i+1}/{len(rows)} | event {f} | viewing {k} | {row['kind']} | {row.get('zone','unclassified')}",
                   "1 Near | 2 Far kitchen | 3 Far other | 4 Excluded | 6 Unsure",
                   "J/K context | R return | V AI overlay | A/D event | Q save"]
            for j,msg in enumerate(lines):cv2.putText(panel,msg,(8,dh+19+j*23),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(win,panel);key=cv2.waitKey(0)&255
            if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
            if chr(key) in ZONES:
                row["zone"]=ZONES[chr(key)];save()
                if all("zone" in x for x in rows):break
                i=next((j for j in range(i+1,len(rows)) if "zone" not in rows[j]),next(j for j,x in enumerate(rows) if "zone" not in x))
                k=rows[i]["frame"]
            elif key==ord("j") and k-1 in cache and k>f-6:k-=1
            elif key==ord("k") and k+1 in cache and k<f+6:k+=1
            elif key==ord("r"):k=f
            elif key==ord("v"):overlay=not overlay
            elif key in (ord("a"),ord("d")):
                i=max(0,min(len(rows)-1,i+(-1 if key==ord("a") else 1)));k=rows[i]["frame"]
    finally:cv2.destroyAllWindows();save()
    print("Zone labels:",[(x["frame"],x["kind"],x.get("zone")) for x in rows])
    for name,zones in (("near",{"near_half"}),("priority",PRIORITY),("far_other",{"far_other"})):
        c=Counter(x["kind"] for x in rows if x.get("zone") in zones)
        print(name,dict(c),"recall:",round(c["TP"]/(c["TP"]+c["FN"]),3) if c["TP"]+c["FN"] else None)
    print("Reviewed zones:",sum("zone" in x for x in rows),"/",len(rows))
    print("Saved:",a.output)
    print("Cached raw pass and actual track may differ. No inference, no verdicts or algorithm changes.")


if __name__=="__main__":main()
