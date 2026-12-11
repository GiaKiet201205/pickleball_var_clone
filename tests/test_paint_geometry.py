import unittest
import numpy as np
from pickvar.paint_geometry import stable_binary_code,service_geometry,select_snapshot,far_projection,public_landing_estimates,outer_polygon,outer_polygon_geometry,classify_point,select_base_projection
from pickvar.court import COURT_W,COURT_L


class PaintGeometryTests(unittest.TestCase):
    def test_binary(self):
        for label,code in (("IN",1),("OUT",2)):
            self.assertEqual(stable_binary_code("retained",label,{"3":label,"5":label,"8":label}),code)
            self.assertIsNone(stable_binary_code("deferred",label,{"3":label,"5":label,"8":label}))
        self.assertIsNone(stable_binary_code("retained","IN",{"3":"IN","5":"IN","8":"UNKNOWN"}))
        self.assertIsNone(stable_binary_code("retained","CLOSE",{"3":"CLOSE","5":"CLOSE","8":"CLOSE"}))

    def test_measured_service_edges(self):
        def edge(a,b,line):return {"negative_edge":{"endpoints":[a,b],"line":line}}
        edges={"left":edge([0,100],[0,0],[1,0,0]),
               "right":edge([100,0],[100,100],[-1,0,100]),
               "baseline":edge([100,100],[0,100],[0,-1,100]),
               "kitchen":edge([0,0],[100,0],[0,1,0])}
        for p,expected in (([50,50],"IN"),([110,50],"OUT"),([100,50],"CLOSE")):
            self.assertEqual(service_geometry(edges,p,5)["geometric_status"],expected)
        self.assertEqual(service_geometry({},[50,50],5)["geometric_status"],"UNKNOWN")

    def test_snapshot_freshness(self):
        snap={4:{"state":"REFINED","projection":{"H":np.eye(3).tolist()},"scene_id":1}}
        span=[{"start":0,"end":30,"scene_id":1}]
        self.assertIsNotNone(select_snapshot(snap,[4],span,8,30)[1])
        self.assertIsNone(select_snapshot(snap,[4],span,20,30)[1])

    def test_far_rotation(self):
        h=np.asarray(far_projection({"H":np.eye(3).tolist()})["H"])
        np.testing.assert_allclose(h@np.array([COURT_W,COURT_L,1]),[0,0,1])

    def test_public_binary_estimates(self):
        events=[dict(type="bounce",frame=f,frame_exact=float(f),t=f/30,source="test",
                     proposal_status=status,ground_contact="unconfirmed",verdict="UNKNOWN")
                for f,status in ((1,"retained"),(2,"retained"),(3,"deferred"),(4,"retained"))]
        rows=[dict(frame=f,source="test",contact=[10,20],geometry={"geometric_status":label},
                   sensitivity={"3":label,"5":label,"8":label},diagnostic_binary_code=code)
              for f,label,code in ((1,"IN",1),(2,"OUT",2),(3,"IN",1),(4,"CLOSE",1))]
        output=public_landing_estimates(events,{"rows":rows})
        self.assertEqual([(e["frame"],e["decision_code"],e["verdict"]) for e in output],[(1,1,"IN"),(2,2,"OUT")])
        self.assertTrue(all(e["estimated"] and e["ground_contact"]=="unconfirmed" for e in output))
        self.assertEqual(events[0]["verdict"],"UNKNOWN")

    def test_complete_outer_outline(self):
        seed=[[0,0],[100,0],[100,100],[0,100]]
        lines={"far_baseline":[0,1,0],"right":[-1,0,100],
               "near_baseline":[0,-1,100],"left":[1,0,0]}
        edges={name:{"negative_edge":{"line":line}} for name,line in lines.items()}
        poly=outer_polygon(edges,seed,1.)
        self.assertIsNotNone(poly)
        for point,status in (([50,50],"IN"),([112,112],"OUT"),([99,50],"CLOSE")):
            self.assertEqual(outer_polygon_geometry([poly],point,5)["geometric_status"],status)
        missing=dict(edges);missing.pop("right")
        self.assertIsNone(outer_polygon(missing,seed,1.))
        wrong=dict(edges);wrong["right"]={"negative_edge":{"line":[1,0,-100]}}
        self.assertIsNone(outer_polygon(wrong,seed,1.))
        conflict=dict(poly,lines=dict(poly["lines"],right=[-1,0,120]))
        self.assertEqual(outer_polygon_geometry([poly,conflict],[110,50],5)["geometric_status"],"CLOSE")

    def test_outer_fallback_preserves_net_guard(self):
        data=dict(net=[0,1,-10],edges={},kitchen={},far_net=None,
                  outer_polygons=[dict(lines={"left":[1,0,0],"right":[-1,0,100],
                                             "far_baseline":[0,1,0],"near_baseline":[0,-1,100]})])
        self.assertEqual(classify_point(data,[50,50],5,1)["geometric_status"],"IN")
        self.assertEqual(classify_point(data,[50,12],5,1)["geometric_status"],"UNKNOWN")
        self.assertEqual(classify_point(data,[50,50],5,1,valid=False)["geometric_status"],"UNKNOWN")
        self.assertEqual(classify_point(data,[50,50],5,1,full_court=False)["geometric_status"],"UNKNOWN")

    def test_base_seed_freshness(self):
        p={"H":np.eye(3).tolist(),"orientation":"baseline"}
        span=[{"start":5,"end":30,"scene_id":1}]
        self.assertIsNone(select_base_projection({4:p},[4],span,6,30))
        self.assertIsNone(select_base_projection({6:dict(p,geometry_held=True)},[6],span,7,30))
        self.assertIsNone(select_base_projection({6:p},[6],span,20,30))
        self.assertEqual(select_base_projection({6:p},[6],span,7,30),p)

    def test_fitted_contact_recovery(self):
        from pickvar.contact_proxy import fitted_support,fitted_bottom
        track={f:dict(f=f,x=50+f,y=40,seg=1,state="det",conf=.8,t=f/30) for f in (7,8,10,11)}
        fit=dict(center_image_xy=[59,45],contact_frame=9.,
                 support_frames=[7,8,10,11],bracket_frames=[8,10],
                 fit_residual_px=.5,leg_mismatch_px=.5)
        e=dict(source="fitted_side_floor",proposal_status="retained",frame=9,frame_exact=9.,
               image_xy=[59,45],scene_id=1,original_ground_evidence="measured_flight_break",measured_fit=fit)
        spans=[dict(start=0,end=20,scene_id=1)]
        self.assertIs(fitted_support(e,track,spans,30,1.),fit)
        cache={f:[dict(box=[track[f]["x"]-2,38,track[f]["x"]+2,42],
                       center=[track[f]["x"],40],clipped=False,conf=.8,origin="full")] for f in (8,10)}
        out=fitted_bottom(e,fit,track,cache,1.)
        self.assertEqual(out["status"],"fitted_proxy")
        self.assertEqual(out["contact_image_xy"],[59.,47.])
        self.assertGreater(out["extra_margin_px"],2.)
        self.assertIsNone(fitted_bottom(e,fit,track,{8:cache[8]},1.))
        self.assertIsNone(fitted_support(dict(e,proposal_status="deferred"),track,spans,30,1.))
        self.assertIsNone(fitted_support(e,track,[dict(start=9,end=20,scene_id=1)],30,1.))
        track[10]["seg"]=2
        self.assertIsNone(fitted_support(e,track,spans,30,1.))

    def test_timed_gap_turn_irregular_samples(self):
        from pickvar.bounce_gap import timed_gap_turns
        from pickvar.contact_proxy import fitted_support
        # Regression from supplied trajectory; confidence is synthetic.
        samples=[(476,17.625,570.83,354.58),(477,17.656,569.58,366.25),
                 (478,17.694,566.67,378.75),(481,17.817,559.6,393.2),
                 (482,17.840,558.33,388.33),(483,17.861,556.,384.6)]
        track={f:dict(f=f,t=t,x=x,y=y,seg=10,state="det",conf=.8) for f,t,x,y in samples}
        spans=[dict(start=470,end=490,scene_id=1)]
        rows=timed_gap_turns(track,spans,28.768451675466007,1.)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["frame"],480)
        self.assertAlmostEqual(rows[0]["frame_exact"],479.71,places=2)
        np.testing.assert_allclose(rows[0]["image_xy"],[563.34,403.46],atol=.05)
        e=dict(rows[0],proposal_status="retained",scene_id=1,
               original_ground_evidence="measured_flight_break")
        self.assertIsNotNone(fitted_support(e,track,spans,28.768451675466007,1.))
        smooth_track={f:dict(p,y=400+1000*(p["t"]-17.77)**2*-1) for f,p in track.items()}
        self.assertEqual(timed_gap_turns(smooth_track,spans,28.768451675466007,1.),[])
        track[481]["seg"]=11
        self.assertEqual(timed_gap_turns(track,spans,28.768451675466007,1.),[])
        track[481]["seg"]=10;track[478]["conf"]=.1
        detail={}
        self.assertIsNone(fitted_support(e,track,spans,28.768451675466007,1.,diagnostics=detail))
        self.assertEqual(detail["reason"],"weak_support_confidence")
        self.assertEqual(timed_gap_turns(track,spans,28.768451675466007,1.),[])

    def test_weak_fit_requires_all_support_boxes(self):
        from pickvar.contact_proxy import fitted_support,fitted_bottom
        track={f:dict(f=f,x=50+f,y=40,seg=1,state="det",conf=c,t=f/30)
               for f,c in ((7,.12),(8,.07),(10,.08),(11,.13))}
        fit=dict(center_image_xy=[59,45],contact_frame=9.,
                 support_frames=[7,8,10,11],bracket_frames=[8,10],
                 fit_residual_px=.5,leg_mismatch_px=.5)
        e=dict(source="fitted_side_floor",proposal_status="retained",frame=9,frame_exact=9.,
               image_xy=[59,45],scene_id=1,original_ground_evidence="measured_flight_break",measured_fit=fit)
        spans=[dict(start=0,end=20,scene_id=1)]
        self.assertIsNone(fitted_support(e,track,spans,30,1.))
        recovered=fitted_support(e,track,spans,30,1.,weak_floor=.05,anchor_conf=.10)
        self.assertEqual(recovered["support_tier"],"box_recheck_required")
        cache={f:[dict(box=[p["x"]-2,38,p["x"]+2,42],center=[p["x"],40],
                       clipped=False,conf=p["conf"],origin="full")] for f,p in track.items()}
        self.assertIsNone(fitted_bottom(e,recovered,track,{8:cache[8],10:cache[10]},1.))
        result=fitted_bottom(e,recovered,track,cache,1.)
        self.assertEqual(result["status"],"fitted_proxy")
        self.assertGreater(result["extra_margin_px"],fitted_bottom(e,fit,track,cache,1.)["extra_margin_px"])
        track[7]["conf"]=.08
        self.assertIsNone(fitted_support(e,track,spans,30,1.,weak_floor=.05,anchor_conf=.10))

    def test_refined_fit_metadata_stays_aligned(self):
        from unittest.mock import patch
        from pickvar.contact_localization import refine_bounce_locations
        fit=dict(center_image_xy=[60,45],contact_frame=9.2,contact_time=.31,
                 support_frames=[5,6,7,8,10,11,12],bracket_frames=[8,10],
                 fit_residual_px=.4,leg_mismatch_px=.5,
                 localization_method="measured_two_leg_intersection")
        event=dict(type="bounce",source="fitted_side_floor",frame=9,frame_exact=9.,
                   image_xy=[50,35],ground_contact="estimated",measured_fit={"old":True})
        with patch("pickvar.contact_localization.fit_contact_center",return_value=fit):
            refined=refine_bounce_locations([event],[],30,"side")[0]
        self.assertEqual(refined["measured_fit"]["center_image_xy"],refined["image_xy"])
        self.assertEqual(refined["measured_fit"]["contact_frame"],refined["frame_exact"])
        self.assertEqual(refined["measured_fit"]["support_frames"],fit["support_frames"])
        self.assertEqual(event["measured_fit"],{"old":True})


if __name__=="__main__":unittest.main()
