"""Reuse coherent neural measurements for replay without changing event evidence."""
from bisect import bisect_right

from .ball_refinement import extend_measured_tracks


def recover_display_track(ball, candidates, spans, times, fps, width, frame_count):
    if not ball or not spans:return list(ball)
    ordered=sorted(spans,key=lambda s:s['start']);starts=[s['start'] for s in ordered]
    def scene(frame):
        index=bisect_right(starts,frame)-1
        if index<0 or frame>ordered[index]['end']:return None
        return ordered[index].get('scene_id',index)
    originals=[dict(p,scene=scene(p['f']),t=p.get('t',times.get(p['f'],p['f']/fps)))
               for p in ball if scene(p['f']) is not None]
    raw={f:dict(t=times.get(f,f/fps),scene=scene(f),candidates=[
            dict(x=float(x),y=float(y),conf=float(conf)) for x,y,conf in points])
         for f,points in candidates.items() if scene(f) is not None}
    recovered=extend_measured_tracks(dict(ball=originals,fps=fps,image_size=[width,0],frames=frame_count),
                                     raw,max_extension_s=.20,min_conf=.15)
    # Preserve all original points, including bracketed interpolation. New
    # points are actual cached detections, never positions from extrapolation.
    result={p['f']:dict(p) for p in ball}
    for point in recovered:
        if point['f'] not in result:
            result[point['f']]=dict(point,display_recovered=True,measurement_source='cached_model_extension')
    return [result[f] for f in sorted(result)]
