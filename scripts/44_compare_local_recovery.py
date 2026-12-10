"""Compare existing local model recovery against cached Tracker V4.
Uses reviewed zone labels only for scoring, never as inference inputs.
No training, preview video, or changes to production settings.
"""
import argparse
import copy
import json
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.config import load_config,resolve
from pickvar.pipeline import analyze_camera


def score(ball,labels,zones,radius):
    track={int(p["f"]):p for p in ball}
    counts={}
    for name in ("near_half","far_kitchen","priority","eligible_invisible"):
        selected=[f for f,z in zones.items() if z==name or
                  (name=="priority" and z in ("near_half","far_kitchen"))]
        c=dict(n=len(selected),correct=0,wrong=0,missing=0,det=0,interp=0,present=0)
        details={}
        for f in sorted(selected):
            m=labels[f];p=track.get(f)
            c["present"]+=int(p is not None)
            if m["kind"]!="visible":continue
            d=math.dist(m["image_xy"],[p["x"],p["y"]]) if p else None
            if d is None:
                c["missing"]+=1;status="missing"
            elif d>radius:
                c["wrong"]+=1;status="wrong"
            else:
                c["correct"]+=1;status="correct"
                if p["state"] in ("det","interp"):c[p["state"]]+=1
            details[f]=(status,d,p)
        counts[name]=(c,details)
    return counts


def ratio(n,d):return f"{100*n/d:.1f}%" if d else "N/A"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--zones",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="0")
    p.add_argument("--score-only",action="store_true")
    a=p.parse_args()
    if a.output.resolve() in (a.report.resolve(),a.zones.resolve()):
        p.error("Use a separate output path")
    report=json.loads(a.report.read_text());z=json.loads(a.zones.read_text())
    video=Path(report["video"]).expanduser().resolve()
    base=report["pipeline"]["unfiltered"];meta=base["meta"]
    w,h=int(meta["width"]),int(meta["height"])
    if (Path(z["video"]).resolve()!=video or z["video_bytes"]!=video.stat().st_size
        or (z["width"],z["height"])!=(w,h)):raise SystemExit("Zone review/source mismatch")
    labels={int(e["frame"]):e for e in z["center_labels"]}
    zones={int(e["frame"]):e["zone"] for e in z["zones"]}
    if set(labels)!=set(zones) or set(labels)!=set(z["frames"]):
        raise SystemExit("Complete zone review first")
    raw={int(e["frame"]):e for e in report["per_frame"]}
    n=int(report["decoded_frames"])
    if set(raw)!=set(range(n)) or any(f not in raw for f in zones):
        raise SystemExit("Expected complete zero-based cached report")
    cfg=load_config();ac=cfg["analyze"]
    if "tracker_config" not in report:raise SystemExit("Missing baseline tracker settings")
    ac["tracker"]=copy.deepcopy(report["tracker_config"])
    ac.update(ball_tiles=any(e.get("tiled",False) for e in raw.values()),
              ball_background_filter=False,ball_local_recovery=True,
              ball_side_recovery=False,write_preview=False,reuse_identical_frames=False)
    model=resolve(report["model"])
    if not model.is_file():raise SystemExit(f"Missing original ball weights: {model}")
    if a.score_only:
        out=json.loads(a.output.read_text())
        if out["video"]!=report["video"] or out["model"]!=report["model"] or out["decoded_frames"]!=n:
            raise SystemExit("Saved comparison differs from baseline")
        local=out["pipeline"]["local_only"]
    else:
        print("Running only local-recovery profile; existing baseline and labels stay unchanged.",flush=True)
        print("Same tracker config:",ac["tracker"],flush=True)
        result=analyze_camera(str(video),"side",cfg,ball_model=str(model),
                              use_pose=True,max_frames=n,device=a.device)
        local={k:result[k] for k in ("meta","ball","events")}
        lm=local["meta"]
        if (int(lm["width"]),int(lm["height"]))!=(w,h) or int(lm["n_frames_processed"])!=n:
            raise SystemExit("Comparison dimensions/frame count differ")
        out=copy.deepcopy(report)
        out["pipeline"]["local_only"]=local
        out["comparison_note"]="Raw per_frame candidates are the original baseline, not the added local detections."
        a.output.parent.mkdir(parents=True,exist_ok=True)
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(out,indent=2,ensure_ascii=False,default=str))
        tmp.replace(a.output)
    radius=6*max(w,h)/1280.
    b=score(base["ball"],labels,zones,radius);v=score(local["ball"],labels,zones,radius)
    print("\nBaseline observations:",meta.get("contact_observations"))
    print("Local observations:",local["meta"].get("contact_observations"))
    for name in ("near_half","far_kitchen","priority"):
        print(f"\n{name}:")
        for title,data in (("V4 baseline",b),("V4 + local",v)):
            c,_=data[name]
            print(f"  {title}: {c} | R={ratio(c['correct'],c['n'])} "
                  f"| conditional P={ratio(c['correct'],c['correct']+c['wrong'])}")
    print("\nPriority sample changes:")
    before=b["priority"][1];after=v["priority"][1]
    for f,(status,d,point) in before.items():
        new,nd,np=after[f]
        if status!="correct" or new!="correct":
            print(f"  {f}: {status} -> {new} | distance {d} -> {nd} | local={np}")
    print("Eligible invisible samples with track present:",b["eligible_invisible"][0]["present"],
          "->",v["eligible_invisible"][0]["present"],"of",v["eligible_invisible"][0]["n"])
    print("Invisible points are review flags, not proven false positives.")
    print("Report:",a.output)
    print("Raw candidates in the saved report remain baseline-only; compare tracking, not raw recall.")
    print("Development sample only. No training or production changes.")


if __name__=="__main__":main()
