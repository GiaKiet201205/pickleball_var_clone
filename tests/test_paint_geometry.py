import unittest
import numpy as np
from pickvar.paint_geometry import stable_binary_code,service_geometry,select_snapshot,far_projection,public_landing_estimates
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


if __name__=="__main__":unittest.main()
