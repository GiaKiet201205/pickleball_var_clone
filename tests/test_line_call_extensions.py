import unittest
import numpy as np
from pickvar.line_call_extensions import paired_line_geometry,trajectory_exits
from pickvar.court import COURT_W,COURT_L


class LineExtensionTests(unittest.TestCase):
    def test_outer_not_center_and_ambiguous(self):
        def edge(a,b,line,inner):
            return dict(negative_edge=dict(endpoints=[a,b],line=line),
                        positive_edge=dict(line=inner,endpoints=[a,b]),
                        fit_rms_px=.2,sampled_fraction=[.1,.9])
        edges={"left":edge([0,100],[0,0],[1,0,0],[1,0,-6]),
               "right":edge([100,0],[100,100],[-1,0,100],[-1,0,94]),
               "baseline":edge([100,100],[0,100],[0,-1,100],[0,-1,94])}
        for x,label in ((3,"IN"),(-4,"OUT"),(0,"CLOSE")):
            result=paired_line_geometry(edges,[x,50],1,[x-2,46,x+2,50],0)
            self.assertEqual(result["geometric_status"],label)
        self.assertIsNone(paired_line_geometry(edges,[3,50],1,[1,46,5,50],.5))
        self.assertIsNone(paired_line_geometry(dict(edges,left=None),[3,50],1,[1,46,5,50],0))

    def test_exit_not_bounce_and_no_reentry(self):
        # Simple rectangular synthetic court in image coordinates.
        # Image x=200..1000, y=100..620.
        h=[[COURT_W/800,0,-200*COURT_W/800],[0,-COURT_L/520,620*COURT_L/520],[0,0,1]]
        snapshots={14:dict(state="REFINED",scene_id=1,projection={"H":h})}
        points=[dict(f=f,x=x,y=500+2*(f-10),t=f/30,seg=1,state="det",conf=.8)
                for f,x in zip(range(10,15),[995,1010,1090,1190,1265])]
        spans=[dict(start=0,end=60,scene_id=1)]
        events=trajectory_exits(points,spans,snapshots,[],30,1280,720)
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]["type"],"trajectory_exit")
        self.assertEqual(events[0]["ground_contact"],"unconfirmed")
        self.assertEqual(events[0]["decision_code"],2)
        self.assertEqual(trajectory_exits(points+[dict(points[-1],f=20,seg=2)],spans,snapshots,[],30,1280,720),[])
        self.assertEqual(trajectory_exits(points,[dict(start=0,end=15,scene_id=1)],snapshots,[],30,1280,720),[])
        self.assertEqual(trajectory_exits(points,spans,snapshots,[dict(type="bounce",proposal_status="retained",frame=12)],30,1280,720),[])


if __name__=="__main__":unittest.main()
