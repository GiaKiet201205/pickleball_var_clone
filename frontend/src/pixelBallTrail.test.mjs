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

test('single bright pixel only accepted for anchored tiny ball with a tight gate',()=>{
 const before={width:20,height:20,data:new Uint8ClampedArray(1600)};
 const now={width:20,height:20,data:before.data.slice()};
 now.data.set([240,240,200,255],4*(10*20+10));
 assert.equal(findMovingBall(now,before,[10,10],{radius:8,expectedArea:2}),null);
 const hit=findMovingBall(now,before,[10,10],{radius:8,expectedArea:2,allowTiny:true});
 assert.ok(hit && hit.x===10 && hit.y===10);
 assert.equal(findMovingBall(now,now,[10,10],{radius:8,expectedArea:2,allowTiny:true}),null);
});
