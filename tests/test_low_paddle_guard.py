import unittest
import numpy as np
from pickvar.bounce_v81 import final_paddle_flag


class LowPaddleGuardTests(unittest.TestCase):
    def pose(self):
        box=np.array([100,100,200,300],float)
        k=np.zeros((17,2),float);c=np.zeros(17)
        for i,p in {7:(145,235),9:(155,260),15:(125,295),16:(175,295)}.items():
            k[i]=p;c[i]=.9
        return box,k,c

    def test_low_racket_and_floor_are_different(self):
        pose=self.pose()
        racket=dict(frame=30,image_xy=[155,250])
        self.assertEqual(final_paddle_flag(racket,[pose],[],1.,30),"low_racket_proximity")
        floor=dict(frame=30,image_xy=[175,295])
        self.assertIsNone(final_paddle_flag(floor,[pose],[],1.,30))
        self.assertIsNone(final_paddle_flag(racket,[],[],1.,30))

    def test_observed_hit_not_trajectory_only(self):
        pose=self.pose()
        event=dict(frame=30,image_xy=[168,280])
        hit=dict(type="hit",frame=30,image_xy=[168,280],source="paddle")
        # Direct arm proximity and the real hit can reject low strokes.
        # Inferred trajectory hit alone must not trigger the extra veto.
        self.assertIsNone(final_paddle_flag(event,[pose],[dict(hit,source="trajectory_inference")],1.,30))
        # Here the point is near the ankle and below the above-feet threshold:
        # even a nearby hit cannot establish which contact occurred.
        self.assertIsNone(final_paddle_flag(event,[pose],[hit],1.,30))
        low=dict(frame=30,image_xy=[161,273])
        real=dict(hit,image_xy=low['image_xy'])
        self.assertIsNone(final_paddle_flag(low,[pose],[dict(real,source='trajectory_inference')],1.,30))
        self.assertEqual(final_paddle_flag(low,[pose],[real],1.,30),'near_observed_racket_contact')

class TemporalPaddleTests(unittest.TestCase):
    pose = LowPaddleGuardTests.pose
    def test_blurred_contact_frame_needs_support_on_both_sides(self):
        from pickvar.bounce_v81 import temporal_paddle_flag
        pose=self.pose()
        event=dict(frame=30,image_xy=[155,250])
        cache={29:[pose],30:[],31:[pose]}
        self.assertEqual(temporal_paddle_flag(event,cache,[],1,30),'temporal_racket_proximity')
        self.assertIsNone(temporal_paddle_flag(event,{29:[pose]},[],1,30))
        self.assertIsNone(temporal_paddle_flag(event,{27:[pose],33:[pose]},[],1,30))
        floor=dict(frame=30,image_xy=[175,295])
        self.assertIsNone(temporal_paddle_flag(floor,cache,[],1,30))


if __name__=="__main__":unittest.main()
