"""Localized bounce candidates must survive ambiguous line geometry."""
import unittest
from pickvar.paint_geometry import public_contact_markers


class ContactMarkersTests(unittest.TestCase):
    def test_close_geometry_keeps_review_marker_without_binary_call(self):
        event=dict(type='bounce',frame=10,t=1/3,source='measured',
                   proposal_status='retained',ground_contact='unconfirmed',scene_id=1)
        row=dict(frame=10,source='measured',contact=[100,200],proxy_status='proxy',
                 geometry={'geometric_status':'CLOSE'})
        markers=public_contact_markers([event],{'rows':[row]})
        self.assertEqual(len(markers),1)
        self.assertEqual(markers[0]['image_xy'],[100,200])
        self.assertNotIn('verdict',markers[0])
        self.assertEqual(markers[0]['ground_contact'],'unconfirmed')
        for change in ({'proposal_status':'deferred'},{'type':'hit'},
                       {'short_exit_estimate':True},{'marker_only':True}):
            self.assertFalse(public_contact_markers([dict(event,**change)],{'rows':[row]}))
        for change in ({'proxy_status':'missing'},{'contact':[float('nan'),200]},
                       {'contact':[100,200,300]}):
            self.assertFalse(public_contact_markers([event],{'rows':[dict(row,**change)]}))

    def test_default_in_policy_keeps_measured_out_and_ground_evidence(self):
        from pickvar.paint_geometry import apply_default_in
        marker=dict(type='bounce',frame=10,t=1/3,source='measured',
                    result_kind='contact_review_marker',image_xy=[100,200],ground_contact='unconfirmed')
        default=apply_default_in([], [marker])[0]
        self.assertEqual((default['verdict'],default['decision_code']),('IN',1))
        self.assertEqual(default['decision_method'],'user_default_in')
        self.assertEqual(default['ground_contact'],'unconfirmed')
        out=dict(marker,verdict='OUT',decision_code=2)
        self.assertEqual(apply_default_in([out],[marker]),[out])
        self.assertNotIn('verdict',marker)
