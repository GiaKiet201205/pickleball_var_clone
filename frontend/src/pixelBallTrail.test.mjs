import test from 'node:test';
import assert from 'node:assert/strict';
import {findMovingBall} from './pixelBallTrail.mjs';
function patch(balls=[]){
 const width=80,height=60,data=new Uint8ClampedArray(width*height*4);
 for(let i=0;i<data.length;i+=4){data[i]=35;data[i+1]=95;data[i+2]=155;data[i+3]=255;}
 for(const [x,y,color=[245,245,245],size=3] of balls)for(let yy=y;yy<y+size;yy++)for(let xx=x;xx<x+size;xx++)data.set([...color,255],(yy*width+xx)*4);
 return {width,height,data,left:0,top:0};
}
test('pixel measurement follows the current frame rather than delayed AI coordinates',()=>{
 const before=patch([[10,20]]),now=patch([[30,20]]);
 const ball=findMovingBall(now,before,[11,21],{radius:45,expectedArea:9});
 assert.ok(ball);assert.equal(ball.x,31);assert.equal(ball.y,21);
});
test('yellow moving ball is measured while a static white marking is ignored',()=>{
 const old=patch([[10,20,[240,240,0]],[50,40]]),now=patch([[28,20,[240,240,0]],[50,40]]);
 const ball=findMovingBall(now,old,[30,21],{radius:50,expectedArea:9});
 assert.equal(ball.x,29);
});
test('no moving pixels cannot be turned into a forecast trail',()=>{
 const image=patch([[30,20]]);assert.equal(findMovingBall(image,image,[31,21]),null);
});
test('ambiguous identical small objects are not guessed',()=>{
 const image=patch([[20,20],[40,20]]);
 assert.equal(findMovingBall(image,patch(),[31,21],{radius:40,expectedArea:9}),null);
});
test('a moving shirt-sized white region is rejected',()=>{
 assert.equal(findMovingBall(patch([[20,10,[250,250,250],22]]),patch(),[30,20]),null);
});

test('a yellow ball cannot jump to a closer moving white patch',()=>{
 const color=[Math.SQRT1_2,Math.SQRT1_2,0];
 const before=patch([[10,20,[240,240,0]],[25,18]]),now=patch([[35,20,[240,240,0]],[26,18]]);
 const ball=findMovingBall(now,before,[28,21],{radius:25,expectedArea:9,expectedColor:color});
 assert.ok(ball);assert.equal(ball.x,36);
 assert.equal(findMovingBall(patch([[26,18]]),patch(),[28,21],{radius:25,expectedArea:9,expectedColor:color}),null);
});
test('an unrelated larger moving object with the ball color cannot take its track',()=>{
 const image=patch([[25,18,[240,240,0],9]]);
 assert.equal(findMovingBall(image,patch(),[28,21],{radius:25,expectedArea:9,expectedColor:[Math.SQRT1_2,Math.SQRT1_2,0]}),null);
});

import {PixelBallTrail} from './pixelBallTrail.mjs';
import {liveBallOverlay} from './overlay.mjs';

test('late detection catches up through buffered frames without inventing a missing point',()=>{
 const tracker=Object.create(PixelBallTrail.prototype);
 tracker.segment=0;
 tracker.reset();
 tracker.width=80;tracker.height=60;
 tracker.frames=[10,20,30,null,50].map((x,i)=>({
   time:i/30,surface:{canvas:patch(x===null?[]:[[x,20]])}
 }));
 tracker.read=image=>image;
 const det={time:1/30,ball:[21,21],ball_state:'det',ball_seg:1,transport:'frames',live_v2:true};
 tracker.seed(det);
 const time=4/30;
 const view=liveBallOverlay([det],time,tracker.trail(time));
 assert.deepEqual(view.ring.ball,[51,21]);
 assert.deepEqual(view.trail.map(p=>p.time),[1/30,2/30,4/30]);
 assert.equal(liveBallOverlay([det],time+.033,view.trail).ring,null);
 assert.deepEqual(liveBallOverlay([det],time+.033,[]).trail,[]);
 assert.equal(liveBallOverlay([det],det.time,[]).ring,det);
});
