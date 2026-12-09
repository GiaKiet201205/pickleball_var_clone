"""Classify existing blind ball-center labels by operational camera coverage.

No new center clicks, inference, court calibration, or training. Manually
classify physical ball location from context, not its image y coordinate.
Unknown, replays, and unsuitable views are excluded from zone metrics.
"""
import argparse
import json
import math
from pathlib import Path
import cv2
import numpy as np

ZONES={"1":"near_half","2":"far_kitchen","3":"far_other",
       "4":"excluded_view","5":"replay","6":"uncertain_zone",
       "7":"eligible_invisible"}
TARGET=("near_half","far_kitchen")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--score-only",action="store_true")
    a=p.parse_args()
    r=json.loads(a.report.read_text());labels=json.loads(a.labels.read_text())
    video=Path(r["video"]).expanduser().resolve()
    run=r["pipeline"]["unfiltered"];meta=run["meta"]
    w,h=int(meta["width"]),int(meta["height"])
    if (Path(labels["video"]).resolve()!=video or labels["video_bytes"]!=video.stat().st_size
        or (labels["width"],labels["height"])!=(w,h)):
        raise SystemExit("Report and reviewed source do not match")
    if a.output.resolve() in (a.labels.resolve(),a.report.resolve()):
        raise SystemExit("Use a separate output file")
    raw={int(x["frame"]):x["candidates"] for x in r["per_frame"]}
    track={int(x["f"]):x for x in run["ball"]}
    marks={int(e["frame"]):e for e in labels["labels"]}
    wanted=sorted(int(f) for f in labels["frames"])
    if not wanted or len(set(wanted))!=len(wanted) or set(wanted)!=set(marks) or any(f not in raw for f in wanted):
        raise SystemExit("Complete the original center review first")
    identity=dict(video=str(video),video_bytes=video.stat().st_size,width=w,height=h,
                  frames=wanted,center_labels=[marks[f] for f in wanted])
    zones={}
    if a.output.exists():
        old=json.loads(a.output.read_text())
        if any(old.get(k)!=v for k,v in identity.items()):
            raise SystemExit("Existing zone review differs; use another output")
        zones={int(e["frame"]):e["zone"] for e in old["zones"]}
        if any(f not in marks or z not in ZONES.values() for f,z in zones.items()):
            raise SystemExit("Invalid zone labels")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        temp=a.output.with_suffix(a.output.suffix+".tmp")
        temp.write_text(json.dumps(dict(identity,zones=[dict(frame=f,zone=zones[f]) for f in sorted(zones)]),indent=2))
        temp.replace(a.output)
    if not a.score_only:
        # JPEG memory cache of context only; no images written to disk.
        cap=cv2.VideoCapture(str(video))
        if not cap.isOpened():raise SystemExit("Cannot open source")
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        last=min(total-1,wanted[-1]+6) if total>0 else wanted[-1]
        context={k for f in wanted for k in range(max(0,f-6),min(last,f+6)+1)}
        cache={}
        scale=min(1.,1200/w,640/h)
        dw,dh=max(1,round(w*scale)),max(1,round(h*scale))
        try:
            for f in range(max(context)+1):
                ok,image=cap.read()
                if not ok:raise RuntimeError(f"Cannot decode frame {f}")
                if f not in context:continue
                if image.shape[:2]!=(h,w):raise RuntimeError("Dimensions changed")
                if (dw,dh)!=(w,h):image=cv2.resize(image,(dw,dh))
                ok,encoded=cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,95])
                if not ok:raise RuntimeError("Context encoding failed")
                cache[f]=encoded
        finally:cap.release()
        idx=next((i for i,f in enumerate(wanted) if f not in zones),0)
        offset=0;win="Camera coverage review"
        cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE)
        print("1 near half (including near kitchen/runoff) | 2 far kitchen | 3 remaining far half")
        print("4 unsuitable view/outside target | 5 replay | 6 uncertain | 7 eligible view, ball invisible")
        print("A/D previous/next sample | J/K context -/+ 1 frame | R return to labeled frame | Q save/quit")
        print("Use physical ball location, not screen height. If unclear, press 6. No AI overlays.",flush=True)
        try:
            while True:
                f=wanted[idx];m=marks[f];k=f+offset
                image=cv2.imdecode(cache[k],cv2.IMREAD_COLOR)
                if offset==0 and m["kind"]=="visible":
                    x,y=m["image_xy"]
                    cv2.drawMarker(image,(round(x*dw/w),round(y*dh/h)),(255,255,0),cv2.MARKER_CROSS,12,1)
                panel=np.zeros((dh+76,dw,3),dtype=np.uint8)
                panel[:dh]=image
                lines=[f"{idx+1}/{len(wanted)} | sample {f} | viewing {k} | {m['kind']} | {zones.get(f,'unclassified')} | done {len(zones)}",
                       "1 Near | 2 Far kitchen | 3 Far other | 4 Excluded | 5 Replay | 6 Unknown | 7 Invisible (live)",
                       "A/D samples | J/K context | R labeled frame | Q save/quit"]
                for i,line in enumerate(lines):
                    cv2.putText(panel,line,(8,dh+19+i*23),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow(win,panel)
                key=cv2.waitKey(40)&255
                if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(win,cv2.WND_PROP_VISIBLE)<1:break
                if chr(key) in ZONES:
                    z=ZONES[chr(key)]
                    if (z in ("near_half","far_kitchen","far_other") and m["kind"]!="visible") or (z=="eligible_invisible" and m["kind"]!="invisible"):
                        print(f"Frame {f}: incompatible with original {m['kind']} label; use 4/5/6 as appropriate",flush=True)
                        continue
                    zones[f]=z;save()
                    idx=min(len(wanted)-1,idx+1);offset=0
                elif key in (ord("a"),ord("A")):idx=max(0,idx-1);offset=0
                elif key in (ord("d"),ord("D")):idx=min(len(wanted)-1,idx+1);offset=0
                elif key in (ord("j"),ord("J")) and offset>-6 and k-1 in cache:offset-=1
                elif key in (ord("k"),ord("K")) and offset<6 and k+1 in cache:offset+=1
                elif key in (ord("r"),ord("R")):offset=0
        finally:
            cv2.destroyAllWindows();save()
    radius=6*max(w,h)/1280.
    def score(name,selected):
        c=dict(visible=0,raw_hit=0,raw_miss=0,track_correct=0,track_missing=0,
               track_wrong=0,correct_det=0,correct_interp=0,raw_hit_track_fail=0)
        for f in selected:
            m=marks[f]
            if m["kind"]!="visible":continue
            point=m["image_xy"];t=track.get(f);c["visible"]+=1
            hit=any(math.dist(q[:2],point)<=radius for q in raw[f])
            c["raw_hit"]+=int(hit);c["raw_miss"]+=int(not hit)
            correct=t is not None and math.dist([t["x"],t["y"]],point)<=radius
            if correct:
                c["track_correct"]+=1
                if t["state"] in ("det","interp"):c["correct_"+t["state"]]+=1
            else:
                c["track_missing" if t is None else "track_wrong"]+=1
                c["raw_hit_track_fail"]+=int(hit)
                print(f"  {name} miss/wrong frame {f}: raw_hit={hit}")
        def ratio(x,y):return f"{100*x/y:.1f}%" if y else "N/A"
        tp=c["track_correct"]
        print(f"{name}: {c}")
        print("  Raw recall:",ratio(c["raw_hit"],c["visible"]),
              "| Track recall:",ratio(tp,c["visible"]),
              "| Track precision conditional on visible labeled frames:",ratio(tp,tp+c["track_wrong"]))
    print(f"\nClassified {len(zones)}/{len(wanted)} | tolerance {radius:.2f}px")
    print("Zone counts:",{z:sum(v==z for v in zones.values()) for z in ZONES.values()})
    for z in ("near_half","far_kitchen","far_other"):
        score(z,[f for f in wanted if zones.get(f)==z])
    score("PRIORITY (near + far kitchen)",[f for f in wanted if zones.get(f) in TARGET])
    neg=[f for f in wanted if zones.get(f)=="eligible_invisible"]
    print("Eligible invisible samples:",len(neg),"| raw candidates present:",sum(bool(raw[f]) for f in neg),
          "| tracker point present:",sum(f in track for f in neg))
    print("Invisible samples are not assigned to a physical zone. Track presence is not necessarily a false detection when occluded.")
    print("Excluded, replay and uncertain samples do not enter zone metrics.")
    if len(zones)!=len(wanted):print("PARTIAL REVIEW: resume with same command")
    print("Original center labels unchanged. No inference or video export. Sample size limits conclusions.")


if __name__=="__main__":main()
