"""Accept the main baseline broadcast view; exclude lateral/cropped shots.

This is a visual court-geometry gate, independent of filenames and timestamps.
Top footage is deliberately not restricted to the baseline camera.
"""
import cv2
import numpy as np
from .court_detection import detect_court_from_lines
from .camera_background import BackgroundAnchor

_UNSET=object()


class PrimaryViewGate:
    def __init__(self,fps,view='side',background_hold=False):
        self.fps=fps;self.view=view;self.interval=max(1,round(fps*.25))
        self.previous=None;self.last_check=-self.interval;self.last_good=None
        self.accepted=view in ('top','topdown');self.reference=None;self.detected=None
        self.reason='overhead' if self.accepted else 'waiting_main_view'
        self.scene_id=0;self.changed=False
        self.reacquire_candidate=None;self.reacquire_hits=0;self.reacquire_required=3
        self.background=BackgroundAnchor() if background_hold and view=='side' else None

    def update(self,f,frame,detected=_UNSET,local_verified=False):
        if self.view in ('top','topdown'):
            self.changed=False;return True
        small=cv2.cvtColor(cv2.resize(frame,(64,36)),cv2.COLOR_BGR2GRAY).astype(float)
        difference=np.abs(small-self.previous) if self.previous is not None else None
        cut=difference is not None and (difference.mean()>12 and np.percentile(difference,90)>40)
        self.previous=small
        was=self.accepted;self.changed=False
        if cut or f-self.last_check>=self.interval:
            if cut:
                self.reacquire_candidate=None;self.reacquire_hits=0
                if self.background is not None:self.background.reset()
            if detected is _UNSET:
                detected = detect_court_from_lines(frame)
                if detected is None and getattr(self, 'aux_court', False):
                    from .court_detection import side_on_net
                    from .aicheckvar import court
                    if not side_on_net(frame):
                        detected = court(frame)
            self.detected=detected;self.last_check=f
            valid=detected is not None and not detected.supports.get('side_on')
            if valid:
                corners=detected.corners/np.asarray([frame.shape[1],frame.shape[0]])
                valid=bool(np.isfinite(corners).all() and (corners>=-.03).all() and (corners<=1.03).all())
                # A zoomed/cropped alternative is not the established main view.
                if valid and self.reference is not None:
                    distance=float(np.linalg.norm(corners-self.reference,axis=1).mean())
                    if distance>=.08:
                        # Another legitimate baseline court can have different
                        # perspective. Require several consistent detections
                        # before replacing the established geometry.
                        if self.reacquire_candidate is not None and float(np.linalg.norm(corners-self.reacquire_candidate,axis=1).mean())<.035:
                            self.reacquire_hits+=1
                        else:
                            self.reacquire_candidate=corners.copy()
                            self.reacquire_hits=1
                        if self.reacquire_hits>=self.reacquire_required:
                            self.reference=corners.copy()
                            self.reacquire_candidate=None;self.reacquire_hits=0
                            self.scene_id+=1;self.changed=True
                        else:
                            valid=False
                    else:
                        self.reacquire_candidate=None;self.reacquire_hits=0
                if valid:
                    if self.reference is None:self.reference=corners.copy()
                    self.last_good=f;self.accepted=True;self.reason='main_baseline_view'
                    if self.background is not None and not local_verified:self.background.set_reference(frame,detected.corners)
            if not valid:
                # Never carry acceptance through a cut or a positive lateral
                # camera detection. Short paint occlusions can keep continuity.
                lateral=detected is not None and detected.supports.get('side_on')
                self.detected=None
                matched=(self.background.verify(frame) if self.background is not None and not cut and not lateral else {})
                if matched.get('verified'):
                    self.accepted=True;self.reason='background_verified_main_view'
                elif cut or lateral or matched.get('reason')=='camera_moved_too_far' or self.last_good is None or f-self.last_good>self.fps*.75:
                    self.accepted=False;self.reason='alternate_view' if lateral else 'main_view_not_visible'
                if lateral:
                    self.reacquire_candidate=None;self.reacquire_hits=0
                    if self.background is not None:self.background.reset()
        if self.accepted!=was or cut:
            self.scene_id+=1;self.changed=True
        return self.accepted

    def status(self):
        return dict(accepted=self.accepted,reason=self.reason,scene_id=self.scene_id,
                    message='Đang phân tích góc chính' if self.accepted else 'Bỏ qua cảnh không phải góc chính')


def restrict_events_to_scenes(events,spans):
    """A cut ends the observed rally; excluded frames cannot create events."""
    if spans is None:return events
    import bisect
    starts=[s['start'] for s in spans];result=[]
    for e in events:
        i=bisect.bisect_right(starts,e['frame_exact'])-1
        if i>=0 and e['frame_exact']<=spans[i]['end']:
            result.append(dict(e,scene_id=spans[i]['scene_id']))
    return result
