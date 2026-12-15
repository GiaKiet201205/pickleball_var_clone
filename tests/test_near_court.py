"""Near-half calls must use ground-contact events and reject unsupported geometry."""
import sys,unittest
from pathlib import Path
from unittest.mock import MagicMock,patch
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pickvar.court import COURT_L,COURT_W,NET_Y,NVZ_Y0,NVZ_Y1,CourtHomography
from pickvar.court_detection import detect_court_from_lines
from pickvar.near_court import apply_near_half_calls,NearCourtTracker
from pickvar.config import load_config

class NearCourtTests(unittest.TestCase):
    def homography(self):
        corners=np.float32([[290,140],[510,140],[670,390],[130,390]])
        target=np.float32([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
        return CourtHomography(cv2.getPerspectiveTransform(corners,target))
    def painted(self,color):
        image=np.full((450,800,3),color,np.uint8);h=self.homography()
        lines=[([0,0],[COURT_W,0]),([0,COURT_L],[COURT_W,COURT_L]),
               ([0,0],[0,COURT_L]),([COURT_W,0],[COURT_W,COURT_L]),
               ([0,NVZ_Y0],[COURT_W,NVZ_Y0]),([0,NVZ_Y1],[COURT_W,NVZ_Y1]),
               ([COURT_W/2,0],[COURT_W/2,NVZ_Y0]),([COURT_W/2,NVZ_Y1],[COURT_W/2,COURT_L])]
        for a,b in lines:
            x,y=np.rint(h.court_to_image([a,b])).astype(int)
            cv2.line(image,tuple(x),tuple(y),(245,245,245),3)
        return image
    def snapshot(self):
        h=self.homography()
        return {0:{'H':h.H.tolist(),'source':'automatic_white_lines','uncertainty_m':.06,'quality':.95}}
    def bounce(self,x,y):
        image_xy=self.homography().court_to_image([[x,y]])[0].tolist()
        return {'type':'bounce','source':'side_vertical','frame':10,'frame_exact':10.,'t':10/30,
                'image_xy':image_xy,'confidence':'high','ground_contact':'confirmed','ground_evidence':'shadow_convergence'}
    def call(self,event,players=None,projections=None,automatic=False):
        return apply_near_half_calls([event],players or {},projections or self.snapshot(),30,load_config(),automatic=automatic)[0]
    def test_painted_lines_are_detected_on_gray_and_blue_surfaces(self):
        for color in [(100,110,105),(160,95,40)]:
            detected=detect_court_from_lines(self.painted(color))
            self.assertIsNotNone(detected)
            self.assertGreater(detected.quality,.65)
            self.assertLess(np.linalg.norm(detected.corners-np.float32([[290,140],[510,140],[670,390],[130,390]]),axis=1).max(),12)
    def test_unmarked_surface_never_claims_a_court(self):
        self.assertIsNone(detect_court_from_lines(np.full((450,800,3),100,np.uint8)))
    def test_in_out_and_touching_line_are_separated(self):
        self.assertEqual(self.call(self.bounce(3,2))['verdict'],'IN')
        self.assertEqual(self.call(self.bounce(-.25,2))['verdict'],'OUT')
        boundary=self.call(self.bounce(0,2))
        self.assertEqual(boundary['verdict'],'REVIEW');self.assertTrue(boundary['needs_review'])
    def test_automatic_side_always_binary_for_near_half_and_line_touch_is_in(self):
        snap=self.snapshot();snap[0].update(view='side',scope='near')
        for x,y,expected in ((3,2,'IN'),(0,2,'IN'),(-.25,2,'OUT'),(-1,2,'OUT')):
            result=self.call(self.bounce(x,y),projections=snap,automatic=True)
            # The automatic path is intentionally binary on the side camera;
            # uncertain line situations are handled by geometry, not REVIEW.
            self.assertEqual(result.get('verdict'),expected)
            self.assertFalse(result.get('needs_review',False))

    def test_far_half_is_not_called(self):
        event=self.bounce(3,NET_Y+1);event['verdict']='IN'
        result=self.call(event)
        self.assertNotIn('verdict',result)
        self.assertEqual(result['court_scope'],'far')
    def test_low_ground_evidence_and_player_contact_are_review_only(self):
        event=self.bounce(3,2);event['ground_contact']='unconfirmed'
        self.assertNotIn('verdict',self.call(event))
        event=self.bounce(3,2);x,y=event['image_xy']
        players={10:[{'bbox':[x-20,y-20,x+20,y+100]}]}
        result=self.call(event,players)
        self.assertEqual(result['verdict'],'REVIEW')
        self.assertEqual(result['line_call_reason'],'possible_airborne_or_player_contact')
    def test_stale_projection_and_missing_court_do_not_emit_in_out(self):
        event=self.bounce(3,2);event['frame_exact']=90
        self.assertNotIn('verdict',self.call(event))
        self.assertNotIn('verdict',self.call(self.bounce(3,2),projections={0:None}))

    def test_camera_motion_uses_landing_time_geometry_and_never_blends_abrupt_cut(self):
        corners=self.homography().court_to_image([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]]).astype(np.float32)
        target=np.float32([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
        def snap(dx):
            points=corners+np.float32([dx,0]);h=cv2.getPerspectiveTransform(points,target)
            return {'H':h.tolist(),'corners':points.tolist(),'source':'automatic_white_lines','uncertainty_m':.06,'scope':'near'}
        snapshots={0:snap(0),15:snap(10)}
        at_landing=CourtHomography(snap(5)['H'])
        event=self.bounce(3,2);event.update(frame_exact=7.5,frame=8,image_xy=at_landing.court_to_image([[3,2]])[0].tolist())
        result=self.call(event,projections=snapshots)
        self.assertLess(np.linalg.norm(np.asarray(result['court_xy'])-[3,2]),.01)
        self.assertNotIn('verdict',self.call(event,projections={0:snap(0),15:snap(100)}))
    def test_brief_paint_occlusion_keeps_geometry_but_cut_and_timeout_clear_it(self):
        frame=self.painted((100,110,105));detected=detect_court_from_lines(frame)
        tracker=NearCourtTracker(30);self.assertIsNotNone(tracker.update(0,frame,detected=detected)[0])
        self.assertIsNotNone(tracker.update(15,frame,detected=None)[0])
        self.assertTrue(tracker.current['geometry_held'])
        self.assertIsNone(tracker.update(30,frame,detected=None)[0])
        tracker.update(45,frame,detected=detected)
        self.assertIsNone(tracker.update(46,np.zeros_like(frame),detected=None)[0])

    def test_tracker_recovers_geometry_after_initial_blank_frames(self):
        tracker=NearCourtTracker(30)
        projection,_=tracker.update(0,np.zeros((450,800,3),np.uint8))
        self.assertIsNone(projection)
        projection,_=tracker.update(15,self.painted((100,110,105)))
        self.assertIsNotNone(projection)
        self.assertTrue(tracker.status()['ready'])

    def test_pipeline_automatically_estimates_sharp_floor_impulse_without_manual_confirmation(self):
        from pickvar.pipeline import analyze_camera
        cfg=load_config();cfg['analyze']['write_preview']=False;cfg['analyze']['reuse_identical_frames']=False
        cfg['analyze']['side_court_stabilize'] = False  # Test a single fixed projection from frame zero.
        frame=self.painted((100,110,105));xy=self.homography().court_to_image([[3,2]])[0]
        detector=MagicMock(side_effect=[[(float(xy[0]),float(xy[1]-10*abs(f-15.3)),.95)] for f in range(32)])
        detector.note='synthetic measured ball'
        detector.recover.return_value=[]
        cap=MagicMock();cap.read.return_value=(True,frame);cap.get.side_effect=[1000*f/30 for f in range(32)]
        with patch('pickvar.pipeline.video_info',return_value={'fps':30,'n_frames':32,'width':800,'height':450}), \
             patch('pickvar.pipeline.cv2.VideoCapture',return_value=cap), \
             patch('pickvar.pipeline.BallDetector',return_value=detector):
            result=analyze_camera('/tmp/nonexistent_near_court_test.webm','side',cfg,use_pose=False)
        self.assertFalse(result['meta']['calibrated'])
        self.assertTrue(result['meta']['near_court_status']['ready'])
        bounce=next(e for e in result['events'] if e['type']=='bounce')
        self.assertEqual(bounce['court_scope'],'near')
        self.assertEqual(bounce['verdict'],'IN')
        self.assertEqual(bounce['ground_contact'],'estimated')
        self.assertFalse(bounce['needs_review'])
        self.assertEqual(bounce['projection_source'],'automatic_white_lines')

    def test_diagnostic_window_keeps_source_frame_numbers_and_counts_only_window_frames(self):
        from pickvar.pipeline import analyze_camera
        cfg=load_config();cfg['analyze']['write_preview']=False;cfg['analyze']['reuse_identical_frames']=False;frame=self.painted((100,110,105))
        cfg['analyze']['tracker']['acquire_confirm'] = 0  # Isolate frame numbering from motion acquisition.
        detector=MagicMock(return_value=[(400.,250.,.95)]);detector.note='window';detector.recover.return_value=[]
        cap=MagicMock();cap.read.return_value=(True,frame);cap.get.side_effect=[1000*f/30 for f in range(30,38)]
        with patch('pickvar.pipeline.video_info',return_value={'fps':30,'n_frames':60,'width':800,'height':450}),patch('pickvar.pipeline.cv2.VideoCapture',return_value=cap),patch('pickvar.pipeline.BallDetector',return_value=detector):
            r=analyze_camera('/tmp/nonexistent_window.mp4','side',cfg,use_pose=False,start_frame=30,max_frames=8)
        self.assertEqual(r['meta']['first_frame'],30);self.assertEqual(r['meta']['n_frames_processed'],8)
        self.assertEqual([p['f'] for p in r['ball']],list(range(30,38)))
        self.assertAlmostEqual(r['ball'][0]['t'],1.)
        cap.set.assert_any_call(cv2.CAP_PROP_POS_FRAMES,30)

if __name__=='__main__':unittest.main()
