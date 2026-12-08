import copy
import unittest
from unittest.mock import patch
from pathlib import Path
from fastapi import HTTPException
from backend.app import main as api
from tests import test_near_court as geometry


class AdjudicationApiTests(unittest.TestCase):
    def setUp(self):
        self.id='rules-test';g=geometry.NearCourtTests();self.h=g.homography()
        event=g.bounce(3,2);event.update(frame=6,frame_exact=6.,t=.2,ground_contact='unconfirmed')
        snapshot=g.snapshot();snapshot[0]['scope']='full'
        raw={'meta':{'width':800,'height':450,'fps':30,'n_frames_processed':90,'calibrated':False},
             'players':{},'events':[event],'court_projections':snapshot,'ball':[]}
        api._jobs[self.id]={'id':self.id,'state':'completed','mode':'doubles','_analysis':raw,
                           'result':{'events':[],'annotations':[{'frame':f,'line_call':None} for f in range(90)],
                                     'rallies':[{'id':1},{'id':2},{'id':3}],'summary':{'total_hits':0}}}

    def tearDown(self):api._jobs.pop(self.id,None)

    def test_confirm_floor_point_creates_spatial_call(self):
        point=self.h.court_to_image([[3,2]])[0].tolist()
        result=api.review_bounce(self.id,api.BounceReview(frame=6,action='confirm',image_xy=point,time=.2,shot_kind='rally'))['result']
        event=result['events'][0]
        self.assertEqual(event['verdict'],'IN');self.assertEqual(event['ground_evidence'],'user_confirmed')
        self.assertEqual(result['summary']['total_bounces'],1)
        self.assertNotIn('match',result)
        self.assertNotIn('annotations',result)
        self.assertEqual(api._jobs[self.id]['result']['annotations'][6]['line_call']['verdict'],'IN')
        result=api.review_bounce(self.id,api.BounceReview(frame=6,action='reject'))['result']
        self.assertEqual(result['summary']['total_bounces'],0)
        self.assertNotIn('verdict',result['events'][0])
        self.assertIsNone(api._jobs[self.id]['result']['annotations'][6]['line_call'])

    def test_top_far_half_can_be_reviewed_and_added_when_detector_missed_it(self):
        point=self.h.court_to_image([[3,10]])[0].tolist()
        result=api.review_bounce(self.id,api.BounceReview(frame=12,action='confirm',image_xy=point,time=.4,shot_kind='rally'))['result']
        event=next(e for e in result['events'] if e['frame']==12)
        self.assertEqual(event['court_scope'],'far');self.assertEqual(event['verdict'],'IN')

    def test_invalid_review_is_rejected_without_altering_events(self):
        original=copy.deepcopy(api._jobs[self.id]['_analysis']['events'])
        for frame,point in ((-1,(2,2)),(999,(2,2)),(6,(900,10)),(6,(float('nan'),2))):
            with self.assertRaises(HTTPException):api.review_bounce(self.id,api.BounceReview(frame=frame,action='confirm',image_xy=point))
        self.assertEqual(api._jobs[self.id]['_analysis']['events'],original)

    def test_floor_review_uses_presented_frame_pts_not_nominal_fps_or_future_frame(self):
        job=api._jobs[self.id]
        for annotation in job['result']['annotations']:annotation['time']=annotation['frame']/24
        point=self.h.court_to_image([[3,2]])[0].tolist()
        result=api.review_bounce(self.id,api.BounceReview(frame=6,action='confirm',image_xy=point,time=.27,shot_kind='rally'))['result']
        event=result['events'][0]
        self.assertEqual(event['frame'],6);self.assertAlmostEqual(event['t'],.25)


    def test_batch_public_events_ignore_legacy_hit_events(self):
        raw=copy.deepcopy(api._jobs[self.id]['_analysis'])
        raw['events']=[dict(type='hit',frame=0,frame_exact=0.,t=0.,player_id=3)]
        _,events,_=api._player_summary(raw)
        self.assertEqual(events,[])

    def test_batch_result_accepts_subframe_ground_time_and_finishes(self):
        raw=copy.deepcopy(api._jobs[self.id]['_analysis'])
        raw['events'][0].update(ground_contact='estimated',ground_frame=6.25,ground_time=6.25/30,verdict='IN')
        with patch.object(api,'analyze_camera',return_value=raw):
            api._run_analysis(self.id,Path('/tmp/batch_subframe_test.webm'),'side','test.webm','doubles')
        self.assertEqual(api._jobs[self.id]['state'],'completed')
        self.assertEqual(api._jobs[self.id]['result']['events'][0]['ground_time'],6.25/30)

    def test_public_camera_uses_analyzed_geometry_instead_of_wrong_request(self):
        raw=copy.deepcopy(api._jobs[self.id]['_analysis'])
        raw['meta'].update(cam='top',view='topdown',n_frames_processed=1)
        raw['events']=[];raw['ball']=[]
        with patch.object(api,'analyze_camera',return_value=raw):
            api._run_analysis(self.id,Path('/tmp/never_seen_name.webm'),'side','new.webm','doubles')
        self.assertEqual(api._jobs[self.id]['result']['camera'],'top')

    def test_batch_publishes_shadow_landing_before_end_of_file_in_both_views(self):
        import numpy as np
        from pickvar.ground_contact import shadow_landings
        for camera,view in [('side','side'),('top','topdown')]:
            projection=dict(H=np.diag([.01,.01,1]).tolist(),scope='near' if camera=='side' else 'full',
                            source='automatic_white_lines',uncertainty_m=.02,view=view)
            points=[dict(f=f,t=f/30,x=200.+f,y=300.,seg=1,conf=.9,state='det') for f in range(16)]
            evidence={f:dict(distance=d,radius=2.,vector=[0.,d]) for f,d in [(7,10.),(8,3.),(9,10.)]}
            def analyze(*args,on_frame,**kwargs):
                meta=dict(width=800,height=450,effective_camera=camera,stable_player_ids=True,near_court=projection)
                for f,point in enumerate(points):
                    meta.update(near_court_changed=f==0,frame_time=f/30,ball_ground_observation=evidence.get(f))
                    on_frame(f,point,[],30,meta,None,np.zeros((450,800,3),np.uint8))
                # This assertion runs while analyze_camera has not returned.
                calls=api._jobs[self.id]['live_line_calls']
                self.assertTrue(any(e['ground_frame']==8 and e['verdict']=='IN' for e in calls),camera)
                return dict(meta=dict(meta,fps=30,n_frames_processed=16,calibrated=False,cam=camera,view=view),
                            ball=points,players={},events=shadow_landings(points,evidence,30),court_projections={0:projection})
            with patch.object(api,'analyze_camera',side_effect=analyze):
                api._run_analysis(self.id,Path('/tmp/shadow_preview.webm'),camera,'new.webm','doubles')
            self.assertEqual(api._jobs[self.id]['state'],'completed')


if __name__=='__main__':unittest.main()
