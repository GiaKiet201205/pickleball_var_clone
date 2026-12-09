"""Synthetic checks for fixed-camera court stabilization, without models or video."""
import unittest
import cv2
import numpy as np
from pickvar.court_detection import DetectedCourt
from pickvar.near_court import NearCourtTracker, apply_near_half_calls
from pickvar.court import CourtHomography
from pickvar.config import load_config


class StableSideCourtTests(unittest.TestCase):
    def setUp(self):
        self.frame=np.full((450,800,3),90,np.uint8)
        self.corners=np.float32([[290,140],[510,140],[670,390],[130,390]])
        self.tracker=NearCourtTracker(30,stabilize=True)

    def detect(self, dx=0):
        return DetectedCourt(self.corners+np.float32([dx,0]),.9,{},4.)

    def update(self,f,dx=0):
        return self.tracker.update(f,self.frame,detected=self.detect(dx))[0]

    def lock(self):
        self.assertIsNone(self.update(0,0))
        self.assertIsNone(self.update(15,1))
        projection=self.update(30,-1)
        self.assertIsNotNone(projection)
        np.testing.assert_allclose(projection['corners'],self.corners)
        return projection

    def test_small_jitter_and_outlier(self):
        self.lock()
        projection=self.update(45,2)
        np.testing.assert_allclose(projection['corners'],self.corners)
        held=self.update(60,40)
        self.assertTrue(held['geometry_held'])
        self.assertFalse(self.tracker.status()['ready'])
        np.testing.assert_allclose(held['corners'],self.corners)
        self.assertIsNone(self.update(75,40))
        self.assertEqual(self.tracker.rejected_updates,2)
        self.assertIsNotNone(self.update(90,0))

    def test_missing_refresh_does_not_erase_acquisition(self):
        self.assertIsNone(self.update(0,0))
        self.assertIsNone(self.tracker.update(15,self.frame,detected=None)[0])
        self.assertIsNone(self.update(30,1))
        projection=self.update(45,-1)
        self.assertIsNotNone(projection)
        np.testing.assert_allclose(projection['corners'],self.corners)

    def test_cut_requires_new_lock(self):
        previous=self.lock()
        self.tracker.reset_geometry()
        self.assertIsNone(self.update(45,40))
        self.assertIsNone(self.update(60,40))
        current=self.update(75,40)
        np.testing.assert_allclose(current['corners'],self.corners+np.float32([40,0]))
        self.assertNotEqual(current['geometry_epoch'],previous['geometry_epoch'])

    def test_held_geometry_cannot_issue_line_call(self):
        self.lock()
        held=self.update(45,40)
        xy=CourtHomography(held['H']).court_to_image([[3,2]])[0].tolist()
        event=dict(type='bounce',frame_exact=45.,frame=45,image_xy=xy,ground_contact='confirmed')
        result=apply_near_half_calls([event],{}, {45:held},30,load_config(),automatic=True)[0]
        self.assertTrue(result['needs_review'])
        self.assertNotIn('verdict',result)


if __name__=='__main__':unittest.main()
