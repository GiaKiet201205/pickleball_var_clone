"""OUT detection uses actual flight/contact and measured paint, not disappearance."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pickvar.court import COURT_W,COURT_L
from pickvar.paint_geometry import measured_outer_edge_outside,classify_point,measure_full_court,public_landing_estimates,estimate_retained_geometry
from pickvar.rally_bounce import measured_floor_proposals
from pickvar.contact_proxy import fitted_support,estimate_bottom


def observation(left=100):
    seed=[[left,100],[left+200,100],[left+200,400],[left,400]]
    e=dict(negative_edge=dict(line=[1,0,-left],endpoints=[[left,400],[left,100]]),
           samples=60,fit_rms_px=.2,sampled_fraction=[.1,.9])
    return dict(corners=seed,edges=dict(left=e))


def trajectory(offset=150):
    return {f:dict(f=f,t=f/60,x=offset+4*f,y=100+8*f if f<3.5 else 128-6*(f-3.5),
                   state='det',conf=.8,seg=1) for f in range(9)}


class OutsideContacts(unittest.TestCase):
    def test_visible_sideline_proves_out_without_other_three_edges(self):
        o=observation()
        for band in (3,5,8):
            result=measured_outer_edge_outside([o],[70,250],band,1.)
            self.assertEqual(result['geometric_status'],'OUT')
            self.assertEqual(result['nearest_limit_edge'],'left')
        self.assertIsNone(measured_outer_edge_outside([o],[200,250],5,1.))
        self.assertIsNone(measured_outer_edge_outside([o],[98,250],5,1.))

    def test_conflicting_measurements_or_unobserved_lines_do_not_prove_out(self):
        self.assertIsNone(measured_outer_edge_outside([observation(100),observation(60)],[80,250],5,1.))
        o=observation();o['edges']['left']['samples']=3
        self.assertIsNone(measured_outer_edge_outside([o],[70,250],5,1.))
        self.assertIsNone(measured_outer_edge_outside([],[70,250],5,1.))

    def test_out_near_net_does_not_require_in_scope_net_half(self):
        data=dict(net=[0,1,-250],edges={},kitchen={},far_net=None,outer_boundary_observations=[observation()])
        self.assertEqual(classify_point(data,[70,250],5,1.)['geometric_status'],'OUT')
        self.assertEqual(classify_point(data,[200,250],5,1.)['geometric_status'],'UNKNOWN')
        self.assertEqual(classify_point(data,[70,250],5,1.,valid=False)['geometric_status'],'UNKNOWN')

    def test_real_paint_pixels_enable_out_with_only_one_visible_sideline(self):
        image=np.full((500,500,3),(60,120,70),np.uint8)
        cv2.line(image,(100,100),(100,400),(255,255,255),4)
        seed=np.float32([[100,100],[300,100],[300,400],[100,400]])
        world=np.float32([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
        projection=dict(H=cv2.getPerspectiveTransform(seed,world).tolist())
        data=measure_full_court(image,projection,[[70,250]],1.)
        self.assertTrue(data.get('outer_boundary_observations'))
        self.assertEqual(classify_point(data,[70,250],8,1.)['geometric_status'],'OUT')
        blank=measure_full_court(np.full_like(image,(60,120,70)),projection,[[70,250]],1.)
        self.assertEqual(classify_point(blank,[70,250],8,1.)['geometric_status'],'UNKNOWN')

    def test_same_bounce_fit_inside_and_outside_and_no_airborne_arc(self):
        span=[dict(start=0,end=10,scene_id=1)]
        inside=measured_floor_proposals(trajectory(150),span,60,1.)
        outside=measured_floor_proposals(trajectory(50),span,60,1.)
        self.assertTrue(inside);self.assertTrue(outside)
        self.assertAlmostEqual(inside[0]['frame_exact'],outside[0]['frame_exact'])
        self.assertAlmostEqual(inside[0]['image_xy'][0]-outside[0]['image_xy'][0],100)
        arc=trajectory()
        for p in arc.values():p['y']=100+8*p['f']-.8*p['f']**2
        self.assertFalse(measured_floor_proposals(arc,span,60,1.))
        self.assertFalse(measured_floor_proposals(trajectory(),[dict(start=0,end=3,scene_id=1),dict(start=4,end=10,scene_id=2)],60,1.))

    def test_outside_flight_requires_main_court_provenance(self):
        seed=np.float32([[100,100],[300,100],[300,400],[100,400]])
        world=np.float32([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
        snapshots={0:dict(H=cv2.getPerspectiveTransform(seed,world).tolist())}
        span=[dict(start=0,end=20,scene_id=1)]
        # A neighbouring court's isolated flight never occupied this court.
        outside=trajectory(50)
        self.assertFalse(measured_floor_proposals(outside,span,60,1.,snapshots=snapshots))
        # The same measured bounce is eligible when its original segment
        # contains an observed approach from the main court.
        shifted={f+10:dict(p,f=f+10,t=(f+10)/60) for f,p in outside.items()}
        shifted[1]=dict(shifted[10],f=1,t=1/60,x=160,y=200)
        shifted[2]=dict(shifted[10],f=2,t=2/60,x=150,y=205)
        self.assertTrue(measured_floor_proposals(shifted,span,60,1.,snapshots=snapshots))

    def test_missing_contact_has_visible_support_not_fabricated_box(self):
        fs=[7,8,9,12,13,14]
        points={f:dict(f=f,t=f/30,x=50+2*f,y=100+10*f if f<10.5 else 205-7*(f-10.5),
                       state='det',conf=.8,seg=1) for f in fs}
        spans=[dict(start=0,end=20,scene_id=1)]
        events=measured_floor_proposals(points,spans,30,1.)
        self.assertTrue(events)
        e=events[0];self.assertNotIn(e['frame'],points)
        e.update(proposal_status='retained',original_ground_evidence='measured_flight_break')
        self.assertIsNotNone(fitted_support(e,points,spans,30,1.))

    def test_contact_frame_recheck_recovers_missing_snapshot_without_guessing(self):
        image=np.full((500,500,3),(60,120,70),np.uint8)
        cv2.line(image,(100,100),(100,400),(255,255,255),4)
        seed=np.float32([[100,100],[300,100],[300,400],[100,400]])
        world=np.float32([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
        projection=dict(H=cv2.getPerspectiveTransform(seed,world).tolist())
        event=dict(type='bounce',frame=2,frame_exact=2.,t=2/30,source='test',image_xy=[70,248],proposal_status='retained')
        proxy=dict(frame=2,source='test',candidate_image_xy=[70,248],contact_image_xy=[70,250],status='proxy',method='bbox_bottom')
        class Capture:
            def isOpened(self):return True
            def read(self):return True,image
            def release(self):pass
        with patch('pickvar.paint_geometry.cv2.VideoCapture',return_value=Capture()), \
             patch('pickvar.paint_geometry.contact_frame_projection',return_value=(projection,projection)) as refresh:
            result=estimate_retained_geometry('fixture',[event],[proxy],{},
                dict(width=500,height=500,fps=30,analysis_spans=[dict(start=0,end=10,scene_id=1)]))
        self.assertEqual(refresh.call_count,1)
        self.assertEqual(result['rows'][0]['projection_recovery'],'same_frame_paint_recheck')
        self.assertEqual(result['rows'][0]['diagnostic_binary_code'],2)
        self.assertEqual(result['rows'][0]['snapshot_frame'],2)
        self.assertEqual(public_landing_estimates([event],result)[0]['verdict'],'OUT')

    def test_different_box_sizes_keep_a_bounded_contact_instead_of_discarding_it(self):
        event=dict(frame=3,source='test',image_xy=[50,50])
        measured=dict(state='det',x=50,y=50,conf=.8)
        boxes=[dict(box=b,center=[50,50],conf=.8,clipped=False,origin='full')
               for b in ([46,46,54,54],[43,43,57,57])]
        proxy=estimate_bottom(event,measured,boxes,1.)
        self.assertEqual(proxy['status'],'bounded_proxy')
        self.assertEqual(proxy['contact_bounds_px'],[[50.,54.],[50.,57.]])
        self.assertEqual(proxy['contact_image_xy'],[50.,55.5])
        self.assertGreaterEqual(proxy['extra_margin_px'],1.5)
        self.assertEqual(len(proxy['bbox_options']),2)

    def test_large_contact_uncertainty_cannot_turn_a_border_case_into_out(self):
        image=np.full((500,500,3),(60,120,70),np.uint8)
        cv2.line(image,(100,100),(100,400),(255,255,255),4)
        seed=np.float32([[100,100],[300,100],[300,400],[100,400]])
        world=np.float32([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
        projection=dict(H=cv2.getPerspectiveTransform(seed,world).tolist())
        event=dict(type='bounce',frame=2,frame_exact=2.,t=2/30,source='test',image_xy=[80,248],proposal_status='retained')
        proxy=dict(frame=2,source='test',candidate_image_xy=[80,248],contact_image_xy=[80,250],
                   status='bounded_proxy',extra_margin_px=30,method='bounded_bbox_bottom')
        class Capture:
            def isOpened(self):return True
            def read(self):return True,image
            def release(self):pass
        with patch('pickvar.paint_geometry.cv2.VideoCapture',return_value=Capture()), \
             patch('pickvar.paint_geometry.contact_frame_projection',return_value=(projection,projection)):
            result=estimate_retained_geometry('fixture',[event],[proxy],{},
                dict(width=500,height=500,fps=30,analysis_spans=[dict(start=0,end=10,scene_id=1)]))
        self.assertEqual(result['rows'][0]['extra_margin_px'],30)
        self.assertNotIn('diagnostic_binary_code',result['rows'][0])
        self.assertFalse(public_landing_estimates([event],result))

    def test_out_publication_keeps_observed_contact_pixels_and_code_two(self):
        event=dict(type='bounce',frame=12,frame_exact=12.4,t=.413,source='measured_rally_floor',proposal_status='retained')
        geometry=measured_outer_edge_outside([observation()],[70,250],5,1.)
        row=dict(frame=12,source=event['source'],contact=[70,250],geometry=geometry,
                 sensitivity={str(b):'OUT' for b in (3,5,8)},diagnostic_binary_code=2)
        output=public_landing_estimates([event],dict(rows=[row]))
        self.assertEqual(output[0]['verdict'],'OUT');self.assertEqual(output[0]['decision_code'],2)
        self.assertEqual(output[0]['image_xy'],[70,250]);self.assertEqual(output[0]['frame_exact'],12.4)
        self.assertEqual(output[0]['type'],'bounce')
        self.assertTrue(output[0]['estimated'])
        self.assertFalse(public_landing_estimates([dict(event,court_context_verified=False)],dict(rows=[row])))
        self.assertTrue(public_landing_estimates([dict(event,court_context_verified=True)],dict(rows=[row])))


if __name__=='__main__':unittest.main()
