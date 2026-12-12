"""Reproducible synthetic fit audit and an UNREVIEWED real-track review queue.

No detector inference, manual labels or automatic ground-truth generation.
Synthetic hit acceptance demonstrates why geometry alone cannot prove a bounce.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickvar.occluded_bounce import curved_occluded_turns, occluded_gap_turns
from pickvar.rally_bounce import measured_floor_proposals


def synthetic_track(rng, fps, missing, kind):
    left,right=12,13+missing
    exact=(left+right)/2+rng.uniform(-.35,.35)
    before=list(range(left-3,left+1));after=list(range(right,right+4))
    vx=rng.uniform(-3,3);vy=rng.uniform(7,12);gravity=rng.uniform(.08,.25)
    impulse=0 if kind=='arc' else vy*rng.uniform(1.5,1.9)
    # A hidden paddle hit can reproduce a bounce-shaped vertical reversal.
    if kind=='hidden_hit':impulse=vy*rng.uniform(1.6,2.8)
    track={}
    for f in before+after:
        t=(f-exact)*60/fps
        noise=rng.normal(0,.8,2)
        track[f]=dict(f=f,t=f/fps,x=350+vx*t+noise[0],
            y=350+vy*t+gravity*t*t-impulse*max(0,t)+noise[1],
            seg=int(f>exact),state='det',conf=.8)
    return track,exact


def simulation(trials,seed):
    rng=np.random.default_rng(seed);rows=[]
    spans=[dict(start=0,end=80,scene_id=1)]
    for fps in (30,60):
        for missing in (2,4,6,8):
            for kind in ('bounce','arc','hidden_hit'):
                counts={'linear':0,'curved':0};errors={'linear':[],'curved':[]}
                for _ in range(trials):
                    track,exact=synthetic_track(rng,fps,missing,kind)
                    for name,method in (('linear',occluded_gap_turns),('curved',curved_occluded_turns)):
                        found=method(track,spans,fps,1.)
                        if not found:continue
                        best=min(found,key=lambda e:abs(e['frame_exact']-exact))
                        counts[name]+=1;errors[name].append(abs(best['frame_exact']-exact))
                rows.append(dict(fps=fps,missing=missing,kind=kind,trials=trials,
                    **{name:dict(accepted=counts[name],acceptance=counts[name]/trials,
                        within_two_frames=sum(e<=2 for e in errors[name])/trials,
                        mean_error_frames=float(np.mean(errors[name])) if errors[name] else None)
                        for name in counts}))
    return dict(seed=seed,noise_sigma_px=.8,rows=rows,
        note='Synthetic candidate fits only. No pose/hand veto here; hidden-hit acceptance is NOT bounce recall. Not video accuracy.')


def cached_review(path):
    result=json.loads(Path(path).read_text())
    meta=result.get('meta',result);fps=meta['fps']
    size=result.get('image_size',[meta.get('width',1280),meta.get('height',720)])
    scale=max(size)/1280
    points=result['ball'];track={p['f']:p for p in points}
    spans=meta.get('analysis_spans')
    if spans is None:
        # Preserve scene boundaries, including repeated cuts with the same ID.
        spans=[]
        for p in sorted(points,key=lambda p:p['f']):
            scene=p.get('scene',p.get('scene_id',0))
            if not spans or spans[-1]['scene_id']!=scene:
                spans.append(dict(start=p['f'],end=p['f'],scene_id=scene))
            else:spans[-1]['end']=p['f']
    snapshots={int(f):p for f,p in result.get('court_projections',{}).items()}
    hidden=curved_occluded_turns(track,spans,fps,scale,weak_floor=.05)
    rally=measured_floor_proposals(track,spans,fps,scale,weak_floor=.05,snapshots=snapshots)
    queue=[dict(e,manual_review='UNREVIEWED',call='',type='candidate')
           for e in hidden+[e for e in rally if e.get('short_exit_estimate')]]
    return dict(video=meta.get('video',result.get('video')),candidates=queue,
        note='Not labels or published calls. Pose/paddle vetoes and measured paint checks have NOT run. Review original video before labeling.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--trials',type=int,default=100)
    parser.add_argument('--seed',type=int,default=20261212)
    parser.add_argument('--cached-result')
    args=parser.parse_args()
    if args.trials<1:parser.error('--trials must be positive')
    report=simulation(args.trials,args.seed)
    if args.cached_result:report['real_track_review']=cached_review(args.cached_result)
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False))
    for fps in (30,60):
        subset=[r for r in report['rows'] if r['fps']==fps and r['kind']=='bounce']
        print(f'{fps} fps synthetic bounce fit: '+', '.join(
            f"gap {r['missing']}: {r['linear']['within_two_frames']:.2f} -> {r['curved']['within_two_frames']:.2f}" for r in subset))
    if args.cached_result:print(f"UNREVIEWED real candidates: {len(report['real_track_review']['candidates'])}")
    print(output)


if __name__=='__main__':main()
