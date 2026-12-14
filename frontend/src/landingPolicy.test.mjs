import test from 'node:test';
import assert from 'node:assert/strict';
import {resultLandingCalls,contactBoundsVerdict} from './overlay.mjs';
const corners=[[100,100],[500,100],[500,500],[100,500]];
const marker={type:'bounce',frame:10,t:1,source:'fit',scene_id:2,result_kind:'contact_review_marker',image_xy:[300,400]};

test('inside is IN, outside is OUT, and the painted boundary is IN',()=>{
  assert.equal(contactBoundsVerdict([300,400],corners),'IN');
  assert.equal(contactBoundsVerdict([600,400],corners),'OUT');
  assert.equal(contactBoundsVerdict([500,400],corners),'IN');
  assert.equal(contactBoundsVerdict([100,100],corners),'IN');
  const perspective=[[250,200],[350,200],[500,500],[100,500]];
  assert.equal(contactBoundsVerdict([110,210],perspective),'OUT');
  assert.equal(contactBoundsVerdict([175,350],perspective),'IN');
  assert.equal(contactBoundsVerdict([300,400],[[0,0],[0,0],[0,0],[0,0]]),null);
});

test('saved contacts are classified from the same court corners as the overlay',()=>{
  for(const [point,expected] of [[[300,400],'IN'],[[600,400],'OUT'],[[500,400],'IN']]){
    const result={meta:{default_in_for_review_contacts:false},contact_markers:[{...marker,image_xy:point}],
      annotations:[{frame:10,scene_id:2,court_corners:corners,court_held:true}]};
    const calls=resultLandingCalls(result);
    assert.equal(calls.length,1);assert.equal(calls[0].verdict,expected);
    assert.equal(calls[0].needs_review,false);
  }
});

test('old default IN is recalculated, and a court from another scene is not reused',()=>{
  const old={...marker,image_xy:[600,400],verdict:'IN',decision_code:1,decision_method:'user_default_in'};
  assert.equal(resultLandingCalls({landing_estimates:[old],court_projections:{0:{corners}}})[0].verdict,'OUT');
  assert.deepEqual(resultLandingCalls({contact_markers:[marker],annotations:[{frame:10,scene_id:3,court_corners:corners}]}),[]);
  assert.deepEqual(resultLandingCalls({contact_markers:[marker],court_projections:{0:{corners}},
    meta:{analysis_spans:[{start:5,end:20,scene_id:2}]}}),[]);
});
