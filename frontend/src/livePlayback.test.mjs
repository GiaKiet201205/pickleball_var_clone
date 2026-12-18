import test from 'node:test';
import assert from 'node:assert/strict';
import {LivePlayback,visibleEvent,continuousStartLead,ProgressivePlayback,progressivePlaybackState} from './livePlayback.mjs';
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


test('progressive playback starts automatically after ten received seconds, even on a long video',()=>{
 const v=new Video();v.duration=623;
 const c=new ProgressivePlayback(v);
 c.update(9.9);assert.equal(v.paused,true);assert.equal(c.state().required,10);
 // No dependence on duration or AI speed. Processing remains incomplete.
 c.update(10);assert.equal(v.paused,false);assert.equal(c.state().started,true);
 v.currentTime=3;c.update(11);assert.equal(v.currentTime,3);assert.equal(v.paused,false);
 c.destroy();assert.equal(v.listeners.size,0);
});
test('watermark underflow pauses before unprocessed video and auto-resumes after a five-second refill',()=>{
 const v=new Video();v.duration=623;const c=new ProgressivePlayback(v);
 c.update(10);v.currentTime=9.8;c.tick();
 assert.equal(v.paused,true);assert.equal(c.state().waiting,true);assert.equal(v.currentTime,9.8);
 c.update(12);assert.equal(v.paused,true);
 c.update(14.8);assert.equal(v.paused,false);assert.equal(v.currentTime,9.8);
 v.currentTime=14.65;c.tick();assert.equal(v.paused,true);
 c.update(19.65);assert.equal(v.paused,false);
 c.destroy();
});
test('seeks cannot bypass annotations; a backward seek into an available chunk can resume',()=>{
 const v=new Video();v.duration=623;const c=new ProgressivePlayback(v);
 c.update(20);v.currentTime=100;c.tick();
 assert.ok(v.currentTime<=20);assert.equal(v.paused,true);
 v.currentTime=5;c.tick();assert.equal(v.paused,false);
 v.pause();v.currentTime=100;c.tick();assert.ok(v.currentTime<=20);
 c.update(40);assert.equal(v.paused,true);assert.equal(c.state().wantsPlay,false);
 c.destroy();
});
test('manual pause is preserved both during playback and while AI refills',()=>{
 const v=new Video(),c=new ProgressivePlayback(v);c.update(10);v.pause();
 c.update(20);assert.equal(v.paused,true);assert.equal(c.state().wantsPlay,false);
 c.requestPlay();assert.equal(v.paused,false);
 v.currentTime=19.8;c.tick();assert.equal(c.state().waiting,true);
 c.requestPause();c.update(30);assert.equal(v.paused,true);
 c.update(60,true);assert.equal(v.paused,true);
 c.requestPlay();assert.equal(v.paused,false);c.destroy();
});
test('short clips and the last partial chunk play on completion without another full buffer',()=>{
 assert.equal(progressivePlaybackState({duration:4,ready:0}).required,4);
 assert.equal(progressivePlaybackState({duration:NaN,ready:10}).canStart,true);
 const v=new Video();v.duration=4;const c=new ProgressivePlayback(v);
 c.update(3);assert.equal(v.paused,true);c.update(4,true);assert.equal(v.paused,false);c.destroy();
 const w=new Video();w.duration=12;const d=new ProgressivePlayback(w);
 d.update(10);w.currentTime=9.8;d.tick();assert.equal(w.paused,true);
 d.update(12,true);assert.equal(w.paused,false);
 w.currentTime=11;d.tick();assert.equal(w.currentTime,11);
 w.ended=true;w.paused=true;w.listeners.get('ended')?.();
 d.update(12,true);assert.equal(w.paused,true);
 // In a real media element seeking to zero clears ended.
 Object.defineProperty(w,'ended',{get:()=>w.currentTime>=w.duration});w.currentTime=12;
 d.requestPlay();assert.equal(w.currentTime,0);assert.equal(w.paused,false);d.destroy();
});
test('autoplay refusal exposes manual start and does not repeatedly retry',async()=>{
 const v=new Video();v.duration=623;const original=v.play.bind(v);let calls=0;
 v.play=()=>{calls++;return Promise.reject(Object.assign(new Error('blocked'),{name:'NotAllowedError'}));};
 const c=new ProgressivePlayback(v);c.update(10);
 await Promise.resolve();await Promise.resolve();
 assert.equal(c.state().blocked,true);assert.equal(c.state().wantsPlay,false);
 c.update(20);assert.equal(calls,1);
 v.play=original;c.requestPlay();assert.equal(v.paused,false);assert.equal(c.state().blocked,false);
 c.destroy();
});
test('asynchronous internal pause does not cancel automatic refill and manual pause before polling wins',async()=>{
 class AsyncVideo extends Video{
   constructor(){super();this.queue=[];}
   play(){this.paused=false;this.queue.push('play');return Promise.resolve();}
   pause(){if(!this.paused){this.paused=true;this.queue.push('pause');}}
   flush(){while(this.queue.length)this.listeners.get(this.queue.shift())?.();}
 }
 const v=new AsyncVideo(),c=new ProgressivePlayback(v);
 c.update(10);v.flush();await Promise.resolve();
 v.currentTime=9.8;c.tick();c.update(15);v.flush();
 assert.equal(v.paused,false);assert.equal(c.state().wantsPlay,true);
 await Promise.resolve();v.pause();
 c.update(20);assert.equal(v.paused,true);v.flush();assert.equal(c.state().wantsPlay,false);
 c.destroy();
});
test('native play cannot bypass the startup buffer or failure',()=>{
 const v=new Video(),c=new ProgressivePlayback(v);
 c.update(2);v.play();assert.equal(v.paused,true);assert.equal(c.state().waiting,true);
 c.update(10);assert.equal(v.paused,false);
 c.fail();assert.equal(v.paused,true);c.update(100,true);c.requestPlay();
 assert.equal(v.paused,true);v.play();assert.equal(v.paused,true);
 c.destroy();
});
