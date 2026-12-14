import unittest
from pickvar.gap_mining import gap_proposals


class GapMiningTests(unittest.TestCase):
    def path(self):
        return [dict(f=f, x=100 + f * 4, y=200 + .2 * f * f, conf=.8,
                     state='det', seg=0, scene=0, t=f / 30)
                for f in range(12) if f not in (5, 6)]

    def test_short_parabolic_gap_has_accurate_unreviewed_predictions(self):
        result = gap_proposals(self.path())
        self.assertEqual(sorted(p['frame'] for p in result), [5, 6])
        for p in result:
            self.assertAlmostEqual(p['x'], 100 + p['frame'] * 4)
            self.assertAlmostEqual(p['y'], 200 + .2 * p['frame']**2)
            self.assertFalse(p['reviewed'])

    def test_scene_boundary_and_known_impact_are_never_filled(self):
        path = self.path()
        for p in path:
            if p['f'] > 5:p['scene'] = 1
        self.assertEqual(gap_proposals(path), [])
        self.assertEqual(gap_proposals(self.path(), [dict(frame_exact=5.)]), [])

    def test_display_interpolation_is_not_evidence(self):
        path = self.path()
        for p in path:p['display_only'] = True
        self.assertEqual(gap_proposals(path), [])

    def test_hidden_direction_change_and_long_gap_are_rejected(self):
        path = self.path()
        for p in path:
            if p['f'] > 6:p['x'] += 40
        self.assertEqual(gap_proposals(path), [])
        self.assertEqual(gap_proposals(self.path(), max_gap=1), [])


if __name__ == '__main__':unittest.main()
