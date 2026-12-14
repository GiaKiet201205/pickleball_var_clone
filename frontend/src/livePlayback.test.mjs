import test from 'node:test';
import assert from 'node:assert/strict';
import {LivePlayback,visibleEvent,continuousStartLead,PreparedPlayback,preparedPlaybackState} from './livePlayback.mjs';
class Video {
 constructor(){this.paused=true;this.currentTime=0;this.listeners=new Map();}
 addEventListener(n,f){this.listeners.set(n,f);} removeEventListener(n){this.listeners.delete(n);}
 play(){this.paused=false;this.listeners.get('play')?.();return Promise.resolve();}
 pause(){this.paused=true;this.listeners.get('pause')?.();}
}
test('play buffers at AI frontier and resumes as settled events arrive',()=>{
 const v=new Video(),c=new LivePlayback(v);c.update(0,true);v.play();
 assert.equal(v.paused,true);assert.equal(c.buffering,true);
 c.update(.5,true);assert.equal(v.paused,false);
 v.currentTime=.55;c.tick();assert.ok(v.currentTime<=.5);assert.equal(v.paused,true);
 c.update(1,true);assert.equal(v.paused,false);
});
test('user pause is respected as more inference arrives',()=>{
 const v=new Video(),c=new LivePlayback(v);c.update(1,true);v.play();v.pause();c.update(2,true);
 assert.equal(v.paused,true);assert.equal(c.wantsPlay,false);
});
test('completed video and replay allow seeking ahead',()=>{
 const v=new Video(),c=new LivePlayback(v);c.update(1,false);v.currentTime=100;c.tick();assert.equal(v.currentTime,100);
 c.destroy();assert.equal(v.listeners.size,0);
});
test('contact indication uses original event time, never the future or an old mark',()=>{
 const events=[{t:1,type:'hit'},{t:2,type:'bounce',ground_time:2.04}];
 assert.equal(visibleEvent(events,.9),null);assert.equal(visibleEvent(events,1.1)?.type,'hit');
 assert.equal(visibleEvent(events,1.9),null);assert.equal(visibleEvent(events,2.05)?.type,'bounce');
});

test('late event delivery and backward seeking keep touch cards on source time',async()=>{
 const {touchesThrough}=await import('./livePlayback.mjs');
 const players=[{id:'P1'},{id:'P2'}],events=[{t:1,type:'hit',player_label:'P1'},{t:2,type:'hit',player_label:'P2'},{t:2.2,type:'hit',player_label:'P2'}];
 const counts=t=>touchesThrough(events,t,players).map(p=>p.hit_count);
 assert.deepEqual(counts(.5),[0,0]);assert.deepEqual(counts(1.2),[1,0]);assert.deepEqual(counts(2.3),[1,2]);
 assert.deepEqual(counts(1.2),[1,0]);
});


test('buffered uploads start only after ten settled seconds and resume without dropping frames',()=>{
 const v=new Video(),c=new LivePlayback(v,()=>{},{initialBuffer:10,resumeBuffer:1});
 c.requestPlay();c.update(9.9,true);
 assert.equal(v.paused,true);
 c.update(10,true);assert.equal(v.paused,false);
 v.currentTime=10;c.tick();assert.equal(v.paused,true);
 c.update(10.5,true);assert.equal(v.paused,true);
 c.update(11,true);assert.equal(v.paused,false);
 v.currentTime=11.5;c.tick();assert.ok(v.currentTime<=11);assert.equal(v.paused,true);
 c.update(20,true);assert.equal(v.paused,false);
 c.destroy();
});

test('a short video can start after final analysis even if ten seconds are unavailable',()=>{
 const v=new Video(),c=new LivePlayback(v,()=>{},{initialBuffer:10,resumeBuffer:1});
 c.requestPlay();c.update(3,true);assert.equal(v.paused,true);
 c.update(4,false);assert.equal(v.paused,false);c.destroy();
});

test('manual play cannot bypass initial buffering and a manual pause is preserved',()=>{
 const v=new Video(),c=new LivePlayback(v,()=>{},{initialBuffer:10,resumeBuffer:1});
 c.update(5,true);v.play();assert.equal(v.paused,true);
 c.update(10,true);assert.equal(v.paused,false);
 v.pause();c.update(30,true);assert.equal(v.paused,true);
 c.destroy();
});

test('sequential files use a short ready buffer and never play before it',()=>{
 const v=new Video(),c=new LivePlayback(v,()=>{},{initialBuffer:.6,resumeBuffer:.6});
 c.requestPlay();c.update(.59,true);assert.equal(v.paused,true);
 c.update(.6,true);assert.equal(v.paused,false);
 v.currentTime=.56;c.tick();assert.equal(v.paused,true);
 c.update(1.2,true);assert.equal(v.paused,false);
 c.destroy();
});

test('continuous upload caps startup at ten seconds regardless of throughput',()=>{
 assert.equal(continuousStartLead(180,1.2),10);
 assert.equal(continuousStartLead(180,.16),10);
 assert.equal(continuousStartLead(180,7.7/29.5),10);
 assert.equal(continuousStartLead(4,1),4);
 assert.equal(continuousStartLead(180,0),10);
 assert.equal(continuousStartLead(NaN,0),10);
});
test('continuous mode does not pause or seek after initial buffering',()=>{
 const v=new Video(),c=new LivePlayback(v,()=>{},{initialBuffer:10,continuous:true});
 c.requestPlay();c.update(9.9,true);assert.equal(v.paused,true);
 c.update(10,true);assert.equal(v.paused,false);
 v.currentTime=10.5;c.tick();assert.equal(v.paused,false);assert.equal(v.currentTime,10.5);
 assert.equal(c.underflow,true);c.update(12,true);assert.equal(c.underflow,false);
 v.pause();c.update(20,true);assert.equal(v.paused,true);c.destroy();
});

test('manual native play and explicit play-now bypass the initial buffer',()=>{
 const v=new Video(),c=new LivePlayback(v,()=>{},{initialBuffer:10,continuous:true});
 c.requestPlay();c.update(2,true);assert.equal(v.paused,true);
 v.play();assert.equal(v.paused,false);assert.equal(c.started,true);
 v.currentTime=3;c.tick();assert.equal(v.currentTime,3);assert.equal(v.paused,false);
 c.destroy();
 const w=new Video(),d=new LivePlayback(w,()=>{},{initialBuffer:10,continuous:true});
 d.requestPlay();d.playNow();assert.equal(w.paused,false);assert.equal(d.started,true);d.destroy();
});
test('seeking during a continuous startup buffer never rewinds the video',()=>{
 const v=new Video(),c=new LivePlayback(v,()=>{},{initialBuffer:10,continuous:true});
 c.requestPlay();c.update(2,true);v.currentTime=25;c.tick();assert.equal(v.currentTime,25);
 c.playNow();assert.equal(v.paused,false);assert.equal(v.currentTime,25);c.destroy();
});

test('prepared playback is user controlled, gated by measured throughput, and never plays raw video',()=>{
 const v=new Video();v.duration=180;
 const c=new PreparedPlayback(v);
 c.update(10,5/29.6);
 assert.equal(c.state().canStart,false);assert.equal(c.start(),false);assert.equal(v.paused,true);
 v.play();assert.equal(v.paused,true);
 c.update(170,5/29.6);assert.equal(c.state().canStart,true);assert.equal(v.paused,true);
 c.start();assert.equal(v.paused,false);
 v.currentTime=170;c.tick();assert.equal(v.paused,true);assert.equal(c.state().interrupted,true);
 c.update(180,5/29.6,true);assert.equal(v.paused,true);c.start();assert.equal(v.paused,false);c.destroy();
});
test('fast and short sources become ready without automatic play',()=>{
 assert.equal(preparedPlaybackState({duration:180,ready:10,rate:1.2}).canStart,true);
 assert.equal(preparedPlaybackState({duration:4,ready:4,rate:.2,completed:true}).canStart,true);
 const v=new Video();v.duration=180;const c=new PreparedPlayback(v);
 c.update(10,1.2);assert.equal(c.state().canStart,true);assert.equal(v.paused,true);c.destroy();
});

test('slow preparation offers a sustainable explicitly chosen speed without raw playback',()=>{
 const v=new Video();v.duration=180;v.playbackRate=1;
 const c=new PreparedPlayback(v);
 c.update(58.8,7.1/29.6);
 assert.equal(c.state().canStart,false);
 assert.ok(c.state().slowerRate>0 && c.state().slowerRate<1);
 assert.equal(c.start(1),false);
 assert.equal(c.start(c.state().slowerRate),true);
 assert.equal(v.paused,false);assert.ok(v.playbackRate<1);
 c.destroy();
});
