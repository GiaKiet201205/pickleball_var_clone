"""Long-video live statistics must stay bounded and never count an event twice."""
import sys
import unittest
from collections import Counter,deque
import numpy as np
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.main import LiveEventSummary
from pickvar.config import load_config
from pickvar.events import compute_events


def people():
    return [{'id':owner,'bbox':[x-5,45,x+5,55]} for owner,x in [(1,100),(2,0)]]


class LivePerformanceTests(unittest.TestCase):
    def test_windowed_counts_match_full_history_without_duplicates(self):
        cfg=load_config();fps=30;labels={1:'P1',2:'P2'}
        summary=LiveEventSummary();raw=deque();recent={};full=[];all_people={}
        guard,window=summary.limits(fps,cfg)
        sizes=[]
        def compute(ball,players,*args):
            sizes.append((len(ball),len(players)))
            return compute_events(ball,players,*args)
        with patch('backend.app.main.compute_events',side_effect=compute):
            for f in range(901):
                phase=f%20;x=phase*10 if phase<=10 else (20-phase)*10
                point={'f':f,'x':float(x),'y':50.,'seg':1,'conf':.9,'state':'det'}
                raw.append(point);full.append(point);recent[f]=people();all_people[f]=people()
                while raw and raw[0]['f']<f-window:raw.popleft()
                for key in list(recent):
                    if key<f-window:recent.pop(key)
                if f%45:continue
                players,bounces,history=summary.update(raw,recent,f,fps,None,'topdown',cfg,labels,Counter())
                expected=Counter(labels[e['player_id']] for e in compute_events(full,all_people,None,fps,'topdown',cfg) if e['type']=='hit')
                self.assertEqual({p['id']:p['hit_count'] for p in players},{label:expected[label] for label in labels.values()})
                self.assertLessEqual(len(history),8)
        self.assertTrue(sizes)
        self.assertLessEqual(max(size[0] for size in sizes),window+1)
        self.assertLessEqual(max(size[1] for size in sizes),window+1)
        self.assertEqual(sum(summary.hits.values()),0)

    def test_in_out_is_previewed_within_live_suffix_before_settlement(self):
        from tests.test_automatic_calls import path
        cfg=load_config();summary=LiveEventSummary()
        # Only the observed first half-second is supplied, no end-of-file pass.
        ball=[dict(p,conf=.9) for p in path()[:16]]
        projection={0:dict(H=np.diag([.01,.01,1]).tolist(),scope='near',view='side',source='automatic_white_lines',uncertainty_m=.02)}
        summary.update(ball,{},15,30,None,'side',cfg,{},Counter(),near_projections=projection)
        self.assertEqual(summary.event_log,[])
        landings=[e for e in summary.provisional_events if e['type']=='bounce']
        self.assertTrue(landings)
        self.assertEqual(landings[0]['verdict'],'IN')
        self.assertLessEqual(.5-landings[0]['t'],.2)

    def test_curved_landing_preview_checks_next_frame_instead_of_emitting_first_unstable_fit(self):
        summary=LiveEventSummary();cfg=load_config()
        floor=dict(type='bounce',source='curved_side_floor',frame=10,frame_exact=10.,t=1/3,ground_contact='estimated',verdict='IN',image_xy=[200,300],impact_motion_px=180)
        with patch('backend.app.main.compute_events',return_value=[floor]):
            summary.update([],{},15,30,None,'side',cfg,{},Counter())
        self.assertEqual(summary.provisional_events,[])
        with patch('backend.app.main.compute_events',return_value=[dict(floor,frame=11,frame_exact=11.,t=11/30,image_xy=[240,350])]):
            summary.update([],{},16,30,None,'side',cfg,{},Counter())
        self.assertEqual(len(summary.provisional_events),1)
        self.assertEqual(summary.provisional_events[0]['verdict'],'IN')
        self.assertEqual(summary.event_log,[])

    def test_hit_faults_are_removed_and_do_not_hide_later_floor_display(self):
        cfg=load_config();summary=LiveEventSummary()
        hit=dict(type='hit',frame=10,frame_exact=10.,player_id=1,t=1/3,fault=True,verdict='OUT')
        floor=dict(type='bounce',frame=20,frame_exact=20.,t=2/3,ground_contact='confirmed',verdict='IN',image_xy=[200,300])
        with patch('backend.app.main.compute_events',return_value=[hit,floor]):
            players,_,_=summary.update([],{},90,30,None,'side',cfg,{1:'P1'},Counter())
        self.assertEqual(players[0]['hit_count'],0)
        self.assertTrue(all(e['type']=='bounce' for e in summary.event_log))
        self.assertEqual(summary.line_calls[0]['verdict'],'IN')



class LiveIncrementalTests(unittest.TestCase):
    def test_event_log_commits_settled_floor_once(self):
        summary=LiveEventSummary();cfg=load_config()
        event=dict(type='bounce',frame=10,frame_exact=10.,t=1/3,ground_contact='confirmed',verdict='IN',image_xy=[200,300])
        with patch('backend.app.main.compute_events',return_value=[event]):
            summary.update([],{},15,30,None,'side',cfg,{},Counter())
            self.assertEqual(summary.event_log,[])
            summary.update([],{},60,30,None,'side',cfg,{},Counter())
            summary.update([],{},90,30,None,'side',cfg,{},Counter())
        self.assertEqual(len(summary.event_log),1)
        self.assertEqual(summary.event_log[0]['type'],'bounce')

    def test_api_streams_event_delta_independently_of_frame_delta(self):
        import backend.app.main as api
        identifier='event-delta-test'
        api._jobs[identifier]=dict(state='processing',_events=[dict(t=1),dict(t=2)],_annotations=[dict(frame=0)],ready_through=2)
        try:
            result=api.get_analysis(identifier,since=1,events_since=1)
            self.assertEqual(result['annotations_delta'],[])
            self.assertEqual(result['events_delta'],[dict(t=2)])
            self.assertEqual(result['events_total'],2)
            self.assertNotIn('_events',result)
        finally:api._jobs.pop(identifier,None)


if __name__=='__main__':unittest.main()
