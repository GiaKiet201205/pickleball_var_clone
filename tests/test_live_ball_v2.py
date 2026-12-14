import math
import unittest

import numpy as np

from pickvar.ball_track_v2 import Config
from pickvar.live_ball_v2 import LiveBallEngine


def arc(k, bounce=30):
    x = 200 + 12 * k
    y = 300 + 14 * k + 0.1 * k * k if k <= bounce else 300 + 14 * bounce + 0.1 * bounce ** 2 - 10 * (k - bounce) + 0.1 * (k - bounce) ** 2
    return x, y


def dets_at(k, rng, miss=()):
    out = [] if k in miss else [(arc(k)[0] + rng.normal(0, 1.2), arc(k)[1] + rng.normal(0, 1.2), .8)]
    out.append((1100., 150., .7))                               # bóng nằm yên
    return out


class LiveEngineTests(unittest.TestCase):
    def run_engine(self, n=70, miss=()):
        rng = np.random.default_rng(1)
        eng = LiveBallEngine(Config(fps=30, width=1280))
        outs = [eng.push(k, dets_at(k, rng, miss)) for k in range(n)]
        return eng, outs

    def test_bounce_is_provisional_then_confirmed_with_bounded_delay(self):
        eng, outs = self.run_engine(miss={12, 13, 40})
        bounces = [e for e in eng.events if e["type"] == "bounce"]
        self.assertEqual(len(bounces), 1, eng.events)
        e = bounces[0]
        self.assertLessEqual(abs(e["frame_exact"] - 30), 1.5)
        self.assertEqual(e["status"], "confirmed")
        self.assertLessEqual(e["first_seen_f"] - 30, 9)         # <= 0.3 s sau cú nảy
        self.assertLessEqual(e["confirmed_f"] - 30, 14)

    def test_static_ball_is_never_the_main_ball(self):
        _, outs = self.run_engine()
        for o in outs:
            if o["ball"] and o["ball"]["state"] == "det":
                self.assertGreater(math.hypot(o["ball"]["x"] - 1100, o["ball"]["y"] - 150), 50)

    def test_output_is_causal(self):
        full, outs_full = self.run_engine(n=70)
        part, outs_part = self.run_engine(n=45)
        for k in range(45):
            a, b = outs_full[k]["ball"], outs_part[k]["ball"]
            self.assertEqual(None if a is None else (round(a["x"], 6), a["state"]),
                             None if b is None else (round(b["x"], 6), b["state"]), k)

    def test_roi_follows_prediction(self):
        eng, outs = self.run_engine(n=20)
        roi = eng.predict_roi()
        self.assertIsNotNone(roi)
        px, py = arc(20)
        self.assertLess(math.hypot(roi[0] - px, roi[1] - py), 25)
        self.assertGreaterEqual(roi[2], 48)

    def test_no_ball_when_only_static_candidates(self):
        eng = LiveBallEngine(Config(fps=30, width=1280))
        for k in range(40):
            self.assertIsNone(eng.push(k, [(1100., 150., .7)])["ball"])


if __name__ == "__main__":
    unittest.main()
