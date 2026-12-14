"""Paint alignment: controlled geometry plus a real indoor court fixture."""
import unittest
from pathlib import Path
import cv2
import numpy as np
from pickvar.court import court_segments
from pickvar.court_detection import DetectedCourt,detect_court_from_lines
from pickvar.court_alignment import CourtPaintScore
from pickvar.near_court import NearCourtTracker


class CourtAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.corners=np.float32([[290,140],[510,140],[670,390],[130,390]])
        self.frame=np.full((450,800,3),(135,90,30),np.uint8)
        h=DetectedCourt(self.corners,1,{}).projection()
        for a,b in court_segments():
            p=np.rint(h.court_to_image([a,b])).astype(int)
            cv2.line(self.frame,tuple(p[0]),tuple(p[1]),(245,245,245),3)

    def test_refine_recovers_shift_against_known_paint(self):
        score=CourtPaintScore(self.frame);shifted=self.corners+[8,0]
        refined,after=score.refine(shifted)
        self.assertGreater(after,score.score(shifted)+.3)
        self.assertLess(np.linalg.norm(refined-self.corners,axis=1).mean(),3)

    def test_no_paint_cannot_establish_initial_lock(self):
        tracker=NearCourtTracker(30,stabilize=True,paint_refine=True)
        blank=np.full_like(self.frame,90)
        for f in (0,15,30,45):
            self.assertIsNone(tracker._stabilize_detection(DetectedCourt(self.corners,.9,{}),blank,f))
        self.assertIsNone(tracker._anchor)

    def test_three_strong_candidates_can_replace_wrong_anchor(self):
        tracker=NearCourtTracker(30,stabilize=True,paint_refine=True)
        wrong=self.corners+[40,0]
        tracker._anchor=wrong.copy();tracker._stable_corners=wrong.copy();tracker._samples=[wrong.copy()]
        for f in (0,15,30):
            result=tracker._stabilize_detection(DetectedCourt(self.corners,.9,{}),self.frame,f)
            if f<30:self.assertIsNone(result)
        self.assertIsNotNone(result)
        self.assertLess(np.linalg.norm(result.corners-self.corners,axis=1).max(),3)

    def test_real_fixture_good_fit_is_preserved(self):
        frame=cv2.imread(str(Path(__file__).parent/'fixtures/baseline_court_30.jpg'))
        detected=detect_court_from_lines(frame);score=CourtPaintScore(frame)
        refined,after=score.refine(detected.corners)
        self.assertGreater(after,.75)
        self.assertGreaterEqual(after,score.score(detected.corners))
        self.assertLess(np.linalg.norm(refined-detected.corners,axis=1).max(),20)


if __name__=='__main__':unittest.main()
