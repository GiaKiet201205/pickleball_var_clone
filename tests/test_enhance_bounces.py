"""Quality-pass integration checks without model weights or video codecs."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pickvar.enhance_bounces import enhance_contacts


class EnhanceBounces(unittest.TestCase):
    def test_quality_pass_keeps_original_points_and_records_context(self):
        points=[dict(f=f,t=f/60,x=100+4*f,y=100+8*f if f<3.5 else 128-6*(f-3.5),
                     state='det',seg=1,scene=0,radius_px=3,conf=.8) for f in range(9)]
        result=dict(video='fixture',fps=60,frames=9,image_size=[1280,720],ball=points,
                    contacts=[],court_projections={},bounce_settings=dict(leg_points=4))
        class Capture:
            index=0
            def isOpened(self):return True
            def read(self):
                if self.index==9:return False,None
                self.index+=1;return True,np.zeros((32,64,3),np.uint8)
            def release(self):pass
        with tempfile.TemporaryDirectory() as folder:
            pose=Path(folder)/'pose.pt';pose.touch()
            with patch('pickvar.enhance_bounces.recover_motion_points',return_value=(points,{})), \
                 patch('pickvar.enhance_bounces.cv2.VideoCapture',return_value=Capture()), \
                 patch('pickvar.enhance_bounces.ball_shadow',return_value=None), \
                 patch('pickvar.enhance_bounces.detect_contact_people',return_value={3:[],4:[]}) as context:
                enhanced,raw=enhance_contacts(result,pose_model=pose)
        self.assertEqual(result['contacts'],[])
        self.assertEqual(enhanced['ball'],points)
        self.assertTrue(enhanced['contacts'])
        self.assertEqual(enhanced['quality_pass']['source_points'],9)
        self.assertTrue(enhanced['quality_pass']['context_available'])
        self.assertTrue(enhanced['bounce_settings']['allow_image_support'])
        self.assertEqual(context.call_count,1)
        self.assertIsInstance(context.call_args.args[1],set)


if __name__=='__main__':unittest.main()
