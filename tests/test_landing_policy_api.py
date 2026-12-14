"""Localized contacts use the detected court boundary for binary decisions."""
import copy
import unittest
from pathlib import Path
from unittest.mock import patch
from backend.app import main as api
from pickvar.paint_geometry import apply_court_bounds

CORNERS = [[100, 100], [500, 100], [500, 500], [100, 500]]

class LandingPolicyApiTests(unittest.TestCase):
    def test_inside_outside_and_line_contacts_become_binary_calls(self):
        for point, expected in [([300., 400.], 'IN'), ([600., 400.], 'OUT'), ([500., 400.], 'IN')]:
            with self.subTest(point=point):
                marker = dict(type='bounce', frame=15, frame_exact=15., t=.5, source='measured_fit',
                    image_xy=point, result_kind='contact_review_marker', ground_contact='unconfirmed')
                raw = dict(meta=dict(video='fixture.mp4', width=1280, height=720, fps=30,
                    n_frames_processed=30, calibrated=False, cam='side'),
                    ball=[], players={}, events=[], full_court_geometry=dict(rows=[], withheld_count=1),
                    bounce_v81=dict(retained=[], deferred=[]), court_projections={0:dict(corners=CORNERS,geometry_held=True)})
                job_id = 'landing-policy-regression'
                api._jobs[job_id] = dict(id=job_id, mode='doubles')
                try:
                    with patch.object(api, 'analyze_camera', return_value=copy.deepcopy(raw)), \
                         patch('pickvar.paint_geometry.public_landing_estimates', return_value=[]), \
                         patch('pickvar.paint_geometry.public_contact_markers', return_value=[marker]), \
                         patch('builtins.print'):
                        api._run_analysis(job_id,Path('/tmp/landing-policy-fixture.mp4'),'side','fixture.mp4','doubles')
                    result = api._jobs[job_id]['result']
                    self.assertEqual(result['meta']['contact_bounds_policy'], 'inside_in_outside_out')
                    self.assertEqual(result['landing_estimates'][0]['verdict'], expected)
                    self.assertFalse(result['landing_estimates'][0]['needs_review'])
                    self.assertEqual(result['summary']['total_bounces'], 1)
                finally:
                    api._jobs.pop(job_id,None);api._job_frames.pop(job_id,None)

    def test_court_outline_never_crosses_a_camera_scene(self):
        marker=dict(type='bounce',frame=15,t=.5,source='fit',image_xy=[300,300],scene_id=2)
        self.assertEqual(apply_court_bounds([], [marker], {0:dict(corners=CORNERS)},
            [dict(start=10,end=20,scene_id=2)]), [])

    def test_obsolete_default_in_is_reclassified_as_outside(self):
        old=dict(type='bounce',frame=15,t=.5,source='fit',image_xy=[600,300],
            verdict='IN',decision_method='user_default_in')
        self.assertEqual(apply_court_bounds([old],[],{0:dict(corners=CORNERS)})[0]['verdict'],'OUT')

    def test_perspective_polygon_is_used_instead_of_its_bounding_rectangle(self):
        polygon=[[250,200],[350,200],[500,500],[100,500]]
        marker=dict(type='bounce',frame=15,t=.5,source='fit',image_xy=[110,210])
        self.assertEqual(apply_court_bounds([], [marker], {0:dict(corners=polygon)})[0]['verdict'],'OUT')
        marker['image_xy']=[175,350]
        self.assertEqual(apply_court_bounds([], [marker], {0:dict(corners=polygon)})[0]['verdict'],'IN')
