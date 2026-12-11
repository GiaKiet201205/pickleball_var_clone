"""Photometric support is measured and tagged separately from neural boxes."""
import unittest
from unittest.mock import patch

import numpy as np

from pickvar.motion_recovery import component_candidates, recover_motion_points
from pickvar.ball_refinement import extend_measured_tracks
from pickvar.video_bounce import fit_bounce_candidates


def anchor(f):
    return dict(f=f,t=f/60,x=20+5*f,y=30,state='det',conf=.8,seg=1,scene=0,geometry_epoch=0,radius_px=3)


def raw_frames():
    return {f:dict(t=f/60,scene=0,geometry_epoch=0,candidates=[dict(x=20+5*f,y=30,conf=.8,
                radius_px=2,measurement_source='motion_component',motion_contrast=96,model_conf=None)]) for f in range(9)}


class MotionRecovery(unittest.TestCase):
    def test_bright_and_dark_components_do_not_depend_on_ball_color(self):
        background=np.full((50,50),120,np.uint8)
        gray=background.copy();mask=np.zeros_like(gray)
        gray[8:11,8:11]=220;mask[8:11,8:11]=255
        gray[30:33,30:33]=30;mask[30:33,30:33]=255
        found=component_candidates(gray,background,mask,origin=(100,200))
        self.assertEqual(len(found),2)
        self.assertTrue(all(p['model_conf'] is None for p in found))
        self.assertEqual({(p['x'],p['y']) for p in found},{(109.,209.),(131.,231.)})

    def test_large_player_component_and_low_contrast_are_rejected(self):
        background=np.full((60,60),120,np.uint8);gray=background.copy();mask=np.zeros_like(gray)
        gray[0:30,0:30]=240;mask[0:30,0:30]=255
        gray[40:43,40:43]=125;mask[40:43,40:43]=255
        self.assertFalse(component_candidates(gray,background,mask))

    def test_extensions_preserve_neural_observations_and_tag_image_support(self):
        original=[anchor(5),anchor(6)]
        result=dict(ball=original,frames=9,fps=60,image_size=[1280,720])
        points=extend_measured_tracks(result,raw_frames())
        self.assertEqual(len(points),9)
        self.assertEqual([p for p in points if p['state']=='det'],original)
        self.assertTrue(all(p['state']=='image_det' and p['measurement_source']=='motion_component'
                            for p in points if p['f'] not in (5,6)))
        self.assertEqual(result['ball'],original)

    def test_ambiguity_and_scene_boundaries_do_not_create_observations(self):
        result=dict(ball=[anchor(5),anchor(6)],frames=9,fps=60,image_size=[1280,720])
        raw=raw_frames()
        for f in (4,7):
            raw[f]['candidates'].append(dict(raw[f]['candidates'][0],x=raw[f]['candidates'][0]['x']+(10 if f==4 else -10)))
        self.assertEqual(len(extend_measured_tracks(result,raw)),2)
        raw=raw_frames()
        for f in (4,7):raw[f]['scene']=1
        self.assertEqual(len(extend_measured_tracks(result,raw)),2)
        raw=raw_frames()
        for f in (4,7):raw[f]['geometry_epoch']=1
        self.assertEqual(len(extend_measured_tracks(result,raw)),2)

    def test_actual_motion_pass_reads_original_indices(self):
        import cv2
        class Capture:
            index=0
            def isOpened(self):return True
            def get(self, prop):return max(0,self.index-1)*1000/60
            def read(self):
                if self.index>=32:return False,None
                image=np.full((128,1280,3),120,np.uint8)
                cv2.circle(image,(20+5*self.index,30),2,(240,240,240),-1)
                self.index+=1
                return True,image
            def release(self):pass
        result=dict(video='fixture',ball=[anchor(20),anchor(21)],frames=32,fps=60,image_size=[1280,128])
        with patch('pickvar.motion_recovery.cv2.VideoCapture',return_value=Capture()):
            points,raw=recover_motion_points(result)
        self.assertEqual(len(raw),32)
        self.assertGreater(len(points),2)
        self.assertEqual([p for p in points if p['state']=='det'],result['ball'])
        self.assertAlmostEqual(raw[10]['t'],10/60)

    def test_image_points_need_explicit_opt_in_and_neural_anchors(self):
        pts=[]
        for f in range(8):
            pts.append(dict(f=f,t=f/60,x=100+4*f,y=100+8*f if f<3.5 else 128-6*(f-3.5),
                            state='image_det',seg=1,scene=0,radius_px=3))
        self.assertFalse(fit_bounce_candidates(pts,60,leg_points=4,allow_image_support=True))
        pts[2]['state']=pts[6]['state']='det'
        self.assertFalse(fit_bounce_candidates(pts,60,leg_points=4))
        events=fit_bounce_candidates(pts,60,leg_points=4,allow_image_support=True)
        self.assertTrue(events)
        self.assertAlmostEqual(events[0]['frame_exact'],3.5)
        pts[2]['state']='pred'
        self.assertFalse(fit_bounce_candidates(pts,60,leg_points=4,allow_image_support=True))


if __name__=='__main__':unittest.main()
