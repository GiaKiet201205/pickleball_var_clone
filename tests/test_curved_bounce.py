"""Physical image-space regression fixtures for shared-acceleration fitting."""
import unittest

from pickvar.curved_bounce import curved_bounce_candidates
from pickvar.contact_context import upper_body_overlap


def curved_track(width=1280,fps=60):
    points=[]
    for step in range(9):
        f=round(step*fps/60);t=step
        x=100+4*t;y=100+8*t+.2*t*t-14*max(0,t-3.5)
        points.append(dict(f=f,t=f/fps,x=x*width/1280,y=y*width/1280,state='det',seg=1,scene=0))
    return points


class CurvedBounce(unittest.TestCase):
    def test_shared_gravity_recovers_continuous_contact(self):
        events=curved_bounce_candidates(curved_track(),60)
        self.assertTrue(events)
        best=max(events,key=lambda e:e['strength'])
        self.assertAlmostEqual(best['frame_exact'],3.5,places=3)
        self.assertAlmostEqual(best['shared_acceleration_reference'],.4,places=3)
        self.assertGreaterEqual(len(best['evidence_frames']),7)
        self.assertEqual(best['ground_contact'],'candidate')

    def test_single_arc_prediction_and_scene_split_do_not_create_contact(self):
        points=curved_track()
        for i,p in enumerate(points):p['y']=100+8*i+.2*i*i
        self.assertFalse(curved_bounce_candidates(points,60))
        points=curved_track()
        for p in points[4:]:p['scene']=1
        self.assertFalse(curved_bounce_candidates(points,60))
        points=curved_track()
        for p in points[:3]:p['state']='pred'
        self.assertFalse(curved_bounce_candidates(points,60))

    def test_resolution_and_timestamps_keep_contact(self):
        for width in (640,1920):
            events=curved_bounce_candidates(curved_track(width,120),120,image_width=width)
            self.assertTrue(events)
            best=max(events,key=lambda e:e['strength'])
            self.assertAlmostEqual(best['t'],3.5/60,places=4)

    def test_context_ignores_empty_bbox_space_and_feet(self):
        k=[[0,0,0] for _ in range(17)]
        for i,xy in {5:(40,30),6:(60,30),7:(30,50),8:(70,50),11:(43,70),12:(57,70)}.items():k[i]=[*xy,.9]
        person=dict(bbox=[10,10,90,150],kpts=k)
        self.assertTrue(upper_body_overlap([50,50],[person],2))
        self.assertTrue(upper_body_overlap([65,40],[person],2))
        self.assertFalse(upper_body_overlap([20,60],[person],2))
        self.assertFalse(upper_body_overlap([50,140],[person],2))
        self.assertFalse(upper_body_overlap([50,50],[dict(person,kpts=[])],2))


if __name__=='__main__':unittest.main()
