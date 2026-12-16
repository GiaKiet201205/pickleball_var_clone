import test from 'node:test';
import assert from 'node:assert/strict';
import { annotationAt, ballTrail, landingCallLabel } from './overlay.mjs';
import {courtAnnotationAt} from './overlay.mjs';
test('short bracket interpolation stays inside measured segment and epoch',()=>{
 const base={transport:'frames',fps:30,epoch:0,ball_seg:2,ball_state:'det'};
 const a={...base,time:1,ball:[10,20]},b={...base,time:1.06,ball:[70,80]};
 const mid=annotationAt([a,b],1.03);
 assert.ok(mid.ball.every((v,i)=>Math.abs(v-[40,50][i])<1e-6));
 assert.equal(mid.ball_state,'interp');assert.equal(mid.display_only,true);
 assert.equal(annotationAt([a,{...b,epoch:1}],1.03).ball_bracketed,undefined);
 assert.equal(annotationAt([a,{...b,ball_seg:3}],1.03).ball_bracketed,undefined);
 assert.equal(annotationAt([a],1.03).ball_bracketed,undefined);
});
test('late court patch wins over older context and blends from arrival time',()=>{
 const corners=[[0,0],[100,0],[100,100],[0,100]];
 const base={epoch:0,primary_view:{accepted:true,scene_id:1}};
 const a={...base,time:1,court_time:1,court_corners:corners};
 const b={...base,time:1.5,court_time:1.5,court_display_received_time:1.7,court_corners:corners.map(p=>p.map(v=>v+10))};
 const fast={...base,time:1.75,court_time:1.5,court_corners:b.court_corners};
 const mixed=courtAnnotationAt([a,b,fast],1.825);
 assert.ok(Math.abs(mixed.court_corners[0][0]-5)<1e-6);
 assert.equal(courtAnnotationAt([a,b,fast],2).court_corners[0][0],10);
 assert.equal(b.court_corners[0][0],10);
 const ballOnly={...base,time:1.8,ball:[20,30]};
 assert.ok(courtAnnotationAt([a,b,ballOnly],1.825));
});
const frames = Array.from({length: 60}, (_, f) => ({frame: f, time: f/60, fps: 60, ball: [f*30, 0]}));
test('fast ball uses decoded frame time without a 10 Hz hold', () => {
  for (const frame of frames) assert.equal(annotationAt(frames,frame.time).ball[0],frame.frame*30);
});
test('missing annotations do not leave a stale ball or predict beyond analysis', () => {
  assert.equal(annotationAt([], 0), null);
  assert.equal(annotationAt([frames[0],frames[6]], .05), null);
  assert.equal(annotationAt(frames, 2), null);
});
test('seeking backwards selects the correct frame', () => {
  assert.equal(annotationAt(frames, .5).frame, 30);
  assert.equal(annotationAt(frames, .1).frame, 6);
});
test('a frame is kept until its presentation interval ends, including paused seeks', () => {
  assert.equal(annotationAt(frames, .015).frame, 0);
  assert.equal(annotationAt(frames, .515).frame, 30);
  assert.equal(annotationAt(frames, .516666667).frame, 31);
});
test('variable frame timestamps choose the containing interval instead of a future point', () => {
  const pts = [{time:0,fps:30,frame:0},{time:.033,fps:30,frame:1},{time:.067,fps:30,frame:2}];
  assert.equal(annotationAt(pts,.060).frame,1);
  assert.equal(annotationAt(pts,.067).frame,2);
  assert.equal(annotationAt(pts,-.1),null);
});
test('consecutive variable-rate frames remain selected for their actual presentation interval',()=>{
  const pts=[{frame:0,time:0,fps:30},{frame:1,time:.08,fps:30},{frame:2,time:.11,fps:30}];
  assert.equal(annotationAt(pts,.07).frame,0);
  assert.equal(annotationAt(pts,.09).frame,1);
  assert.equal(annotationAt([pts[0],pts[2]],.07),null);
});

test('trail uses only recent past measurements and follows backwards seeks', () => {
  const trail=ballTrail(frames,.5);
  assert.equal(trail.at(-1).frame,30);
  assert.ok(trail[0].time>=.5-.28);
  assert.equal(ballTrail(frames,.1).at(-1).frame,6);
});
test('trail breaks at occlusion and segment changes rather than drawing an invented flight', () => {
  const points=frames.map(p=>({...p,ball_seg:1,ball_state:'det'}));
  points[28].ball=null;
  assert.deepEqual(ballTrail(points,.5).map(p=>p.frame),[29,30]);
  assert.deepEqual(ballTrail(points,28/60),[]);
  points[30].ball_seg=2;
  assert.deepEqual(ballTrail(points,.5).map(p=>p.frame),[30]);
  assert.deepEqual(ballTrail(points,2),[]);
});

const {peopleAnnotationAt}=await import('./overlay.mjs');
const streamPerson={time:2,transport:'frames',players:[{id:'P1'}]};
assert.equal(annotationAt([streamPerson],2.3),null);
assert.equal(peopleAnnotationAt([streamPerson],2.3),streamPerson);
assert.equal(peopleAnnotationAt([streamPerson],2.7),null);
assert.equal(peopleAnnotationAt([{...streamPerson,primary_view:{accepted:false}}],2.1),null);

const {visibleLineCall,stampEventArrivals}=await import('./overlay.mjs');
test('live trail draws measured history despite inference delay, with no forecast',()=>{
 const samples=Array.from({length:8},(_,i)=>({time:i*.1,transport:'frames',sample_fps:10,ball:[i*10,4],ball_state:'det',ball_seg:1}));
 assert.equal(ballTrail(samples,.78).length,4);
 assert.deepEqual(ballTrail(samples,.91),[]);
 assert.deepEqual(ballTrail(samples,1.3),[]);
 samples[5].ball=null;
 assert.deepEqual(ballTrail(samples,.78).map(p=>Math.round(p.time*10)),[6,7]);
});
test('late IN OUT remains visible from arrival but replays use actual landing time',()=>{
 const history=new Map(),call={type:'bounce',t:2,ground_time:2,ground_contact:'estimated',verdict:'IN'};
 const [event]=stampEventArrivals([call],history,2.8,3);
 assert.equal(visibleLineCall([event],3.4,{live:true,epoch:3}),event);
 assert.equal(visibleLineCall([event],3.4,{live:false}),null);
 assert.equal(visibleLineCall([event],3.4,{live:true,epoch:4}),null);
 assert.equal(visibleLineCall([event],1.9,{live:true,epoch:3}),null);
 assert.equal(stampEventArrivals([call],history,3.5,3)[0].display_received_time,2.8);
 assert.equal(visibleLineCall([{...event,ground_contact:'rejected'}],2.9,{live:true,epoch:3}),null);
});

const {liveLandingDisplays}=await import('./overlay.mjs');
test('qualified live badge lasts long enough to read, but yields to a racket contact',()=>{
 const history=new Map(),call={type:'bounce',t:2,ground_contact:'estimated',verdict:'IN',image_xy:[100,100]};
 stampEventArrivals([call],history,2.5,0);
 assert.equal(liveLandingDisplays([],history,3,0).length,1);
 assert.equal(liveLandingDisplays([],history,3.8,0).length,0);
 assert.equal(liveLandingDisplays([],history,3,1).length,0);
 assert.equal(liveLandingDisplays([{type:'hit',t:2.05,image_xy:[101,100]}],history,3,0).length,0);
});

const {mergeLandingDisplays}=await import('./overlay.mjs');
test('court panel and video share held live calls without duplicating a landing',()=>{
 const call={type:'bounce',t:2,ground_time:2,scene_id:1,verdict:'IN'};
 assert.equal(mergeLandingDisplays([], [call]).length,1);
 assert.equal(mergeLandingDisplays([call],[{...call,t:2.05,ground_time:2.05}]).length,1);
 assert.equal(mergeLandingDisplays([call],[{...call,t:3,ground_time:3}]).length,2);
});

test('occluded hypotheses never appear as a third result', () => {
 const marker={type:'bounce',frame:12,t:.4,image_xy:[125,350],scene_id:1,occluded:true,verdict:'REVIEW',ground_contact:'unconfirmed',result_kind:'occluded_contact_estimate'};
 const calls=[marker];
 assert.equal(visibleLineCall(calls,.39),null);
 assert.equal(visibleLineCall(calls,.5),null);
 assert.equal(visibleLineCall(calls,2),null);
 assert.equal(landingCallLabel(marker),'');
 assert.equal(marker.decision_code,undefined);
 const binary={...marker,result_kind:'single_camera_estimate',verdict:'IN',decision_code:1};
 assert.equal(visibleLineCall([binary,marker],.5),binary);
 assert.equal(landingCallLabel(binary),'1 — IN');
 assert.equal(visibleLineCall([binary],.5),binary);
 assert.equal(visibleLineCall([{...binary,decision_code:2}],.5),null);
 const exit={type:'trajectory_exit',result_kind:'trajectory_exit_estimate',decision_code:2,verdict:'OUT',t:.4};
 assert.equal(visibleLineCall([exit],.5),exit);
 assert.equal(landingCallLabel(exit),'2 — OUT');
 assert.equal(visibleLineCall([{...marker,image_xy:[NaN,3]}],.5),null);
});


test('outside floor contact retains source pixels and appears only at contact time',()=>{
 const call={type:'bounce',frame:50,frame_exact:50.2,t:1.673,image_xy:[70,250],
   verdict:'OUT',decision_code:2,ground_contact:'unconfirmed',estimated:true,result_kind:'single_camera_estimate'};
 assert.equal(visibleLineCall([call],1.6),null);
 assert.equal(visibleLineCall([call],1.7),call);
 assert.deepEqual(visibleLineCall([call],1.7).image_xy,[70,250]);
 assert.equal(visibleLineCall([call],3),null);
 assert.equal(landingCallLabel(call),'2 — OUT');
});

const {isBinaryLandingCall}=await import('./overlay.mjs');
test('short outgoing leg OUT uses only the binary OUT label',()=>{
 const call={type:'bounce',t:1,image_xy:[70,250],verdict:'OUT',decision_code:2,
   ground_contact:'unconfirmed',result_kind:'trajectory_landing_estimate'};
 assert.equal(isBinaryLandingCall(call),true);
 assert.equal(visibleLineCall([call],.9),null);
 assert.equal(visibleLineCall([call],1.1),call);
 assert.equal(landingCallLabel(call),'2 — OUT');
 assert.equal(isBinaryLandingCall({...call,verdict:'IN',decision_code:1}),false);
 assert.equal(isBinaryLandingCall({...call,image_xy:[NaN,2]}),false);
});

test('review contact markers survive missing IN/OUT and respect time, seek and scene', async () => {
  const {visibleContactMarkers}=await import('./overlay.mjs');
  const marker={type:'bounce',result_kind:'contact_review_marker',t:1,image_xy:[100,200],scene_id:2};
  assert.deepEqual(visibleContactMarkers([marker],1.1,2),[marker]);
  assert.deepEqual(visibleContactMarkers([marker],.9,2),[]);
  assert.deepEqual(visibleContactMarkers([marker],2.3,2),[]);
  assert.deepEqual(visibleContactMarkers([marker],1.1,3),[]);
  assert.deepEqual(visibleContactMarkers([{...marker,result_kind:'trajectory_exit_estimate'}],1.1,2),[]);
});

test('localized review contacts default to IN without replacing an OUT',async()=>{
 const {defaultInCalls}=await import('./overlay.mjs');
 const marker={type:'bounce',frame:8,t:.3,source:'measured',result_kind:'contact_review_marker',ground_contact:'unconfirmed',image_xy:[20,40]};
 const [call]=defaultInCalls([],[marker]);
 assert.equal(call.verdict,'IN');assert.equal(call.decision_code,1);
 assert.equal(call.ground_contact,'unconfirmed');
 const out={...marker,verdict:'OUT',decision_code:2};
 assert.deepEqual(defaultInCalls([out],[marker]),[out]);
 assert.equal(marker.verdict,undefined);
});

test('ball ring follows measured source dimensions with no arbitrary cap or fallback',async()=>{
 const {ballRingRadius}=await import('./overlay.mjs');
 assert.equal(ballRingRadius(4,.5,1),2.5);
 assert.equal(ballRingRadius(50,1,1),50.5);
 assert.equal(ballRingRadius(null,1,2),null);
 assert.equal(ballRingRadius(.1,.1,1),.51);
});

test('only bracketed interpolation joins a short measured trail',()=>{
 const points=Array.from({length:5},(_,f)=>({frame:f,time:f/30,fps:30,ball:[f*10,20],ball_seg:1,ball_state:'det'}));
 points[2]={...points[2],ball_state:'interp',ball_bracketed:true};
 assert.equal(ballTrail(points,4/30).length,5);
 assert.equal(ballTrail(points,2/30).length,3);
 points[2].ball_bracketed=false;
 assert.deepEqual(ballTrail(points,4/30).map(p=>p.frame),[3,4]);
 points[2].ball_state='pred';points[2].ball_bracketed=true;
 assert.deepEqual(ballTrail(points,4/30).map(p=>p.frame),[3,4]);
});


test('live court holds briefly between AI frames, never through rejected geometry',async()=>{
 const {courtAnnotationAt}=await import('./overlay.mjs');
 const a={time:1,court_corners:[[0,0],[10,0],[10,10],[0,10]],primary_view:{accepted:true}};
 assert.equal(courtAnnotationAt([a],1.4),a);
 assert.equal(courtAnnotationAt([a],1.7),null);
 assert.equal(courtAnnotationAt([a,{time:1.2,primary_view:{accepted:false}}],1.3),null);
 assert.equal(courtAnnotationAt([a,{time:1.2,court_corners:null}],1.3),null);
 assert.equal(courtAnnotationAt([a],.9),null);
});


test('v2 shows a recent measured trail without drawing predicted positions or crossing scenes',()=>{
 const base={transport:'frames',live_v2:true,epoch:0,primary_view:{accepted:true,scene_id:1},ball_seg:1,sample_fps:20};
 const a={...base,time:1,ball:[1,2],ball_state:'det'},b={...base,time:1.05,ball:[3,4],ball_state:'pred'},c={...base,time:1.10,ball:[5,6],ball_state:'det'};
 assert.deepEqual(ballTrail([a,b,c],1.30).map(p=>p.time),[1,1.1]);
 assert.deepEqual(ballTrail([a,b,c],1.7),[]);
 assert.deepEqual(ballTrail([a,b,c,{...base,time:1.2,primary_view:{scene_id:2},ball:null}],1.3),[]);
});

test('split lane holds court through missing scene and delayed ball context; expires and resets',()=>{
 const corners=[[0,0],[100,0],[120,150],[-20,150]];
 const scene=(time,extra={})=>({time,epoch:0,court_split_lane:true,court_scene_sample:true,court_scene_view:{accepted:true,scene_id:1},court_scene_corners:corners,...extra});
 const ball=(time,extra={})=>({time,epoch:0,court_split_lane:true,primary_view:null,...extra});
 const a=scene(1), miss=scene(1.5,{court_scene_corners:null,court_scene_view:{accepted:false,reason:'main_view_not_visible',scene_id:2}});
 assert.deepEqual(courtAnnotationAt([a,miss,ball(2)],2.1).court_corners,corners);
 assert.equal(courtAnnotationAt([a,miss,ball(5.1)],5.1),null);
 assert.equal(courtAnnotationAt([a,scene(2,{court_scene_reset:true,court_scene_corners:null}),ball(2.1)],2.2),null);
 assert.equal(courtAnnotationAt([a,ball(2,{epoch:1})],2.1),null);
 assert.deepEqual(courtAnnotationAt([a,scene(2,{court_scene_reset:true}),ball(2.1)],2.2).court_corners,corners);
});

test('live ring uses fresh ball samples and ignores scene-only annotations',async()=>{
 const {currentLiveBall}=await import('./overlay.mjs');
 const a={time:1,epoch:0,fps:30,ball:[10,20],ball_state:'det'};
 assert.equal(currentLiveBall([a,{time:1.01,epoch:0}],1.02),a);
 assert.equal(currentLiveBall([a],1.1),null);
 assert.equal(currentLiveBall([a,{time:1.01,epoch:0,ball:null}],1.02),null);
 assert.equal(currentLiveBall([a,{time:1.01,epoch:0,court_scene_reset:true}],1.02),null);
 const px={time:1.1,ball:[20,30]};
 assert.equal(currentLiveBall([a],1.1,[px]),px);
});

test('buffered file keeps a court through a short same-scene miss only',async()=>{
 const {bufferedCourtAt}=await import('./overlay.mjs');
 const a={time:0,frame:0,fps:30,scene_id:1,court_corners:[[0,0],[10,0],[10,10],[0,10]]};
 const b={time:1/30,frame:1,fps:30,scene_id:1,court_corners:null};
 assert.equal(bufferedCourtAt([a,b],b.time),a);
 assert.equal(bufferedCourtAt([a,{...b,scene_id:2}],b.time),null);
 assert.equal(bufferedCourtAt([a,{...b,primary_view:{accepted:false}}],b.time),null);
});

test('buffered player markers interpolate only the same observed identity and never cross scenes',async()=>{
 const {peopleAnnotationAt}=await import('./overlay.mjs');
 const p={id:'P1',track_id:8,state:'det',bbox:[0,0,20,40]};
 const a={time:0,frame:0,fps:30,buffered_file:true,scene_id:1,player_sample:true,players:[p]};
 const mid={...a,time:.1,frame:3,player_sample:false};
 const b={...a,time:.2,frame:6,players:[{...p,bbox:[20,0,40,40]}]};
 assert.deepEqual(peopleAnnotationAt([a,mid,b],.1).players[0].bbox,[10,0,30,40]);
 assert.deepEqual(peopleAnnotationAt([a,mid,{...b,scene_id:2}],.1).players[0].bbox,p.bbox);
 assert.deepEqual(peopleAnnotationAt([a,mid,{...b,players:[{...b.players[0],track_id:9}]}],.1).players[0].bbox,p.bbox);
 assert.deepEqual(peopleAnnotationAt([a,{...mid,time:.25}],.25).players,[]);
});
test('verified buffered results never promote review markers or trajectory exits',async()=>{
 const {resultLandingCalls}=await import('./overlay.mjs');
 const good={type:'bounce',result_kind:'single_camera_estimate',verdict:'OUT',decision_code:2,ground_contact:'confirmed',t:2};
 const bad={...good,ground_contact:'unconfirmed',t:3};
 const exit={...good,result_kind:'trajectory_landing_estimate',t:4};
 assert.deepEqual(resultLandingCalls({meta:{verified_buffered_calls:true},landing_estimates:[good,bad,exit],contact_markers:[{type:'bounce',t:1}]}),[good]);
});

test('one missed player sample is bridged only by the same measured track',async()=>{
 const {peopleAnnotationAt}=await import('./overlay.mjs');
 const p={id:'P1',track_id:8,state:'det',bbox:[0,0,20,40]};
 const a={time:0,frame:0,fps:30,buffered_file:true,scene_id:1,player_sample:true,players:[p]};
 const missing={...a,time:.15,frame:5,players:[]};
 const b={...a,time:.3,frame:9,players:[{...p,bbox:[30,0,50,40]}]};
 assert.deepEqual(peopleAnnotationAt([a,missing,b],.15).players[0].bbox,[15,0,35,40]);
 assert.deepEqual(peopleAnnotationAt([a,missing],.15).players,[]);
 assert.deepEqual(peopleAnnotationAt([a,missing,{...b,players:[{...p,track_id:9}]}],.15).players,[]);
});

test('presented ring matches the actual source frame, including decoder rounding',async()=>{
 const {presentedBallAt}=await import('./overlay.mjs');
 const frames=[0,1,2,3].map(f=>({frame:f,time:f/60+.0002,fps:60,ball:[f*25,10],ball_state:'det',ball_radius_px:4}));
 assert.equal(presentedBallAt(frames,1/60).frame,1);
 assert.equal(presentedBallAt([frames[0],frames[2]],1/60),null);
 assert.equal(presentedBallAt([{...frames[1],ball_state:'interp'}],1/60),null);
 assert.equal(presentedBallAt([{...frames[1],ball_state:'interp',ball_ring:[25,10],ball_ring_source:'verified_pixels'}],1/60).frame,1);
 assert.equal(presentedBallAt([{...frames[1],primary_view:{accepted:false}}],1/60),null);
});
