import test from 'node:test';
import assert from 'node:assert/strict';
import {FrameStreamClient,packFrame,mergeStreamEvents,upsertAnnotation,frameSocketUrl} from './frameStream.mjs';
class Socket {
 constructor(){this.sent=[];this.closed=false;}send(x){this.sent.push(x);}close(){this.closed=true;this.onclose?.();}
 message(x){this.onmessage({data:JSON.stringify(x)});}
}
function setup(options={}) {
 const socket=new Socket(),results=[];
 const client=new FrameStreamClient({...options,url:'ws://test/api/live',camera:'top',mode:'doubles',socketFactory:()=>socket,encode:options.encode || (async()=>new Uint8Array([1,2]).buffer),onResult:x=>results.push(x),now:()=>1});
 const video={paused:false,ended:false,seeking:false,videoWidth:100,currentTime:0,pause(){throw Error('must not pause playback');},play(){throw Error('must not control playback');}};
 client.connect();socket.onopen();socket.message({type:'ready'});return {client,socket,video,results};
}
test('frames stream without uploading or pausing; only one frame is in flight',async()=>{
 const {client,socket,video}=setup();
 assert.equal(await client.submit(video,{mediaTime:1}),true);
 assert.equal(await client.submit(video,{mediaTime:2}),false);
 assert.equal(socket.sent.length,2);assert.equal(client.skipped,1);
 socket.message({type:'frame_result',sequence:1,epoch:0});
 assert.equal(await client.submit(video,{mediaTime:3}),true);
 const data=socket.sent.at(-1),n=new DataView(data).getUint32(0,true),h=JSON.parse(new TextDecoder().decode(new Uint8Array(data,4,n)));
 assert.equal(h.time,3); // Latest source frame, no queue of old frames.
});
test('pause does not send more frames and a seek discards the old response',async()=>{
 const {client,socket,video,results}=setup();await client.submit(video,{mediaTime:1});client.seek();
 socket.message({type:'frame_result',epoch:0,sequence:1});assert.equal(results.length,0);
 video.paused=true;assert.equal(await client.submit(video,{mediaTime:2}),false);
 video.paused=false;await client.submit(video,{mediaTime:3});socket.message({type:'frame_result',epoch:1,sequence:2});assert.equal(results.length,1);
});
test('initial connection and pause never start background inference',async()=>{
 const {client,socket,video}=setup();assert.equal(socket.sent.length,1);
 video.paused=true;await client.submit(video,{mediaTime:2});assert.equal(socket.sent.length,1);client.close();assert.equal(socket.closed,true);
});
test('late committed contacts replace provisional ones without double counting',()=>{
 const first={type:'hit',player_label:'P1',t:1,event_status:'provisional'};
 const result=mergeStreamEvents([], [{...first,event_status:'settled'}], [first]);
 assert.equal(result.events.length,1);assert.equal(result.committed.length,1);
 assert.equal(mergeStreamEvents(result.committed,[first],[]).events.length,1);
});
test('seeking back preserves timestamp ordering of stored overlays',()=>{
 let items=upsertAnnotation([{time:1},{time:3}],{time:2});items=upsertAnnotation(items,{time:1,updated:true});
 assert.deepEqual(items.map(x=>x.time),[1,2,3]);assert.equal(items[0].updated,true);
});
test('frame protocol and websocket origin are independent of a video file path',()=>{
 const packet=packFrame({time:1},new Uint8Array([1,2,3]).buffer);assert.ok(packet.byteLength>7);
 assert.equal(frameSocketUrl('https://example.test:8443'),'wss://example.test:8443/api/live');
});

test('two-frame pipeline overlaps encoding with inference and stays bounded',async()=>{
 const {client,socket,video}=setup({maxInFlight:2});
 assert.equal(await client.submit(video,{mediaTime:1}),true);
 assert.equal(await client.submit(video,{mediaTime:1.03}),true);
 assert.equal(await client.submit(video,{mediaTime:1.06}),false);
 socket.message({type:'frame_result',sequence:1,epoch:0});
 assert.equal(await client.submit(video,{mediaTime:1.1}),true);
 assert.equal(client.pending.size,2);
 client.seek();socket.message({type:'frame_result',sequence:2,epoch:0});
 assert.equal(client.pending.size,1);
});

test('pixel observations retain the captured frame timestamp for server validation',async()=>{
 const pixels=[[.933,10,20],[.967,15,20],[1,20,20]];let captured;
 const {client,socket,video}=setup({ballObservations:t=>{captured=t;return pixels;}});
 await client.submit(video,{mediaTime:1});
 const packet=socket.sent.at(-1),n=new DataView(packet).getUint32(0,true);
 const header=JSON.parse(new TextDecoder().decode(new Uint8Array(packet,4,n)));
 assert.equal(captured,header.time);assert.deepEqual(header.ball_pixels,pixels);
});


test('uploaded video requests the live file scope, without a file upload',()=>{
 const {socket}=setup({source:'file'});
 assert.deepEqual(JSON.parse(socket.sent[0]),{type:'start',camera:'top',mode:'doubles',source:'file'});
 assert.equal(socket.sent.length,1);
});


test('out-of-order JPEG encoders cannot build a stale frame backlog',async()=>{
 const resolvers=[];
 const {client,socket,video}=setup({maxInFlight:2,encode:()=>new Promise(resolve=>resolvers.push(resolve))});
 const first=client.submit(video,{mediaTime:1}),second=client.submit(video,{mediaTime:1.04});
 resolvers[1](new Uint8Array([1]).buffer);assert.equal(await second,true);
 resolvers[0](new Uint8Array([1]).buffer);assert.equal(await first,false);
 assert.equal(socket.sent.length,2);assert.equal(client.skipped,1);
});


test('latest-only mailbox replaces old frames while inference is busy',async()=>{
 const {client,socket,video}=setup({latestOnly:true});
 video.currentTime=1;await client.submit(video,{mediaTime:1});
 video.currentTime=1.03;await client.submit(video,{mediaTime:1.03});
 video.currentTime=1.06;await client.submit(video,{mediaTime:1.06});
 assert.equal(socket.sent.length,2);assert.equal(client.pending.size,1);assert.equal(client.skipped,1);
 socket.message({type:'frame_result',sequence:1,epoch:0});
 const data=socket.sent.at(-1),n=new DataView(data).getUint32(0,true),h=JSON.parse(new TextDecoder().decode(new Uint8Array(data,4,n)));
 assert.equal(h.time,1.06);assert.equal(client.pending.size,1);assert.equal(client.queued,null);
 video.currentTime=1.09;await client.submit(video,{mediaTime:1.09});client.seek();
 socket.message({type:'frame_result',sequence:2,epoch:0});assert.equal(socket.sent.length,3);
});

test('scene patch preserves ball data and never acknowledges a ball frame',async()=>{
 const {client,socket,video,results}=setup();
 await client.submit(video,{mediaTime:1});
 socket.message({type:'scene_result',lane:'scene',epoch:0,sequence:1,annotation:{time:1,players:[{id:'P1'}]}});
 assert.equal(client.pending.size,1);assert.equal(results.length,1);
 const ball={time:1,epoch:0,ball:[30,40],ball_state:'det'};
 const merged=upsertAnnotation([ball],{...results[0].annotation,epoch:0});
 assert.deepEqual(merged[0].ball,[30,40]);assert.equal(merged[0].players[0].id,'P1');
 client.seek();socket.message({type:'scene_result',epoch:0,annotation:{time:1}});
 assert.equal(results.length,1);
});
