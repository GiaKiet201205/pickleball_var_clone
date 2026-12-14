// Per-frame image measurements. Event inference accepts only intervals whose
// two endpoints agree with model measurements; forecasts are never observations.
export function findMovingBall(current,previous,prediction,{radius=80,expectedArea=16,maxSpan=24,expectedColor=null,requireMotion=true,allowTiny=false}={}) {
  const {width:w,height:h,data}=current,old=previous.data,n=w*h;
  const mask=new Uint8Array(n),seen=new Uint8Array(n),queue=new Int32Array(n);
  for(let i=0;i<n;i++){
    const j=i*4,r=data[j],g=data[j+1],b=data[j+2],hi=Math.max(r,g,b),lo=Math.min(r,g,b);
    mask[i]=((g>110 && r>75 && b<g*.85 && r>g*.6) || (hi>190 && lo>140 && hi-lo<85)) ? 1 : 0;
  }
  const candidates=[];
  for(let i=0;i<n;i++){
    if(!mask[i] || seen[i])continue;
    let head=0,tail=1,area=0,moved=0,sx=0,sy=0,red=0,green=0,blue=0,weight=0,x0=w,x1=0,y0=h,y1=0;queue[0]=i;seen[i]=1;
    while(head<tail){
      const k=queue[head++],x=k%w,y=(k/w)|0,j=k*4;
      const bright=Math.max(data[j],data[j+1],data[j+2]);
      area++;weight+=bright;sx+=x*bright;sy+=y*bright;red+=data[j];green+=data[j+1];blue+=data[j+2];
      x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
      if(Math.max(Math.abs(data[j]-old[j]),Math.abs(data[j+1]-old[j+1]),Math.abs(data[j+2]-old[j+2]))>22)moved++;
      for(let yy=Math.max(0,y-1);yy<=Math.min(h-1,y+1);yy++)for(let xx=Math.max(0,x-1);xx<=Math.min(w-1,x+1);xx++){
        const next=yy*w+xx;if(mask[next] && !seen[next]){seen[next]=1;queue[tail++]=next;}
      }
    }
    if(area<(allowTiny && expectedArea<=4 ? 1 : 2) || area>Math.max(100,expectedArea*7) || Math.max(x1-x0+1,y1-y0+1)>maxSpan || requireMotion && moved<Math.max(1,area*.12))continue;
    const x=sx/weight+(current.left||0),y=sy/weight+(current.top||0),distance=Math.hypot(x-prediction[0],y-prediction[1]);
    if(distance>radius || area===1 && (!allowTiny || distance>Math.min(radius,12) || (!moved && requireMotion)))continue;
    const length=Math.hypot(red,green,blue),color=[red/length,green/length,blue/length];
    if(expectedColor && (Math.hypot(...color.map((v,i)=>v-expectedColor[i]))>.22 || area<expectedArea*.35 || area>expectedArea*3))continue;
    candidates.push({x,y,area,color,score:distance/radius+.12*Math.abs(Math.log(area/expectedArea))});
  }
  candidates.sort((a,b)=>a.score-b.score);
  if(!candidates.length || candidates[1] && candidates[1].score-candidates[0].score<.12)return null;
  return candidates[0];
}

export class PixelBallTrail {
  constructor(){this.pool=[];this.frames=[];this.points=[];this.cursor=0;this.segment=0;this.enabled=false;this.velocity=[0,0];this.backendSamples=[];this.tracking=false;this.patch=[this.canvas(true),this.canvas(true)];this.tiny=[this.canvas(true),this.canvas(true)];}
  canvas(cpu=false){const canvas=document.createElement('canvas');return {canvas,ctx:canvas.getContext('2d',{willReadFrequently:cpu})};}
  reset(){this.frames=[];this.points=[];this.enabled=false;this.velocity=[0,0];this.backendSegment=null;this.profile=null;this.backendSamples=[];this.lastSeed=null;this.tracking=false;this.segment++;}
  read(surface,left,top,w,h,index){const p=this.patch[index];p.canvas.width=w;p.canvas.height=h;p.ctx.drawImage(surface,left,top,w,h,0,0,w,h);return {width:w,height:h,data:p.ctx.getImageData(0,0,w,h).data,left,top};}
  cut(previous,current){
    const images=this.tiny.map((p,i)=>{p.canvas.width=32;p.canvas.height=18;p.ctx.drawImage(i?current:previous,0,0,32,18);return p.ctx.getImageData(0,0,32,18).data;});
    let sum=0;for(let i=0;i<images[0].length;i+=4)sum+=Math.abs(images[0][i]-images[1][i])+Math.abs(images[0][i+1]-images[1][i+1])+Math.abs(images[0][i+2]-images[1][i+2]);
    return sum/(32*18*3)>24;
  }
  capture(video,time){
    if(!video.videoWidth || this.frames.at(-1)?.time>=time)return;
    if(this.width!==video.videoWidth || this.height!==video.videoHeight){this.reset();this.pool=[];this.width=video.videoWidth;this.height=video.videoHeight;}
    const surface=this.pool[this.cursor] ||= this.canvas();this.cursor=(this.cursor+1)%36;
    this.frames=this.frames.filter(f=>f.surface!==surface);
    if(surface.canvas.width!==this.width || surface.canvas.height!==this.height){surface.canvas.width=this.width;surface.canvas.height=this.height;}
    surface.ctx.drawImage(video,0,0);
    const current={time,surface};const previous=this.frames.at(-1);
    if(previous && this.cut(previous.surface.canvas,surface.canvas)){this.points=[];this.frames=[];this.backendSamples=[];this.lastSeed=null;this.profile=null;this.backendSegment=null;this.enabled=false;this.tracking=false;this.segment++;}
    this.frames.push(current);
    if(this.tracking && previous)this.follow(previous,current);
  }
  follow(previous,current){
    const last=this.points.at(-1);if(!last || current.time<=last.time)return;
    const age=current.time-last.time;if(age>.12 || current.time-this.seedTime>.55){this.tracking=false;return;}
    const speed=Math.hypot(...this.velocity),radius=Math.min(96,Math.max(speed ? 18 : 42,14+speed*age*1.8));
    const prediction=[last.ball[0]+this.velocity[0]*age,last.ball[1]+this.velocity[1]*age];
    const left=Math.max(0,Math.floor(prediction[0]-radius)),top=Math.max(0,Math.floor(prediction[1]-radius));
    const right=Math.min(this.width,Math.ceil(prediction[0]+radius)),bottom=Math.min(this.height,Math.ceil(prediction[1]+radius));
    if(right-left<4 || bottom-top<4)return;
    const image=this.read(current.surface.canvas,left,top,right-left,bottom-top,0),before=this.read(previous.surface.canvas,left,top,right-left,bottom-top,1);
    const scale=Math.max(this.width,this.height)/1080;
    let ball=findMovingBall(image,before,prediction,{radius,expectedArea:this.profile?.area ?? Math.max(6,8*scale*scale),expectedColor:this.profile?.color,maxSpan:Math.max(14,18*scale),allowTiny:this.profile?.area<=4});
    // Broadcast files can encode the same image twice. A still-visible ball
    // is an image observation; it must not trigger a broad reacquisition.
    if(!ball && age<=.045 && speed<35 && this.profile?.area>=2)ball=findMovingBall(image,before,last.ball,{radius:2,expectedArea:this.profile.area,expectedColor:this.profile.color,maxSpan:Math.max(14,18*scale),requireMotion:false});
    // Retry briefly without drawing a guessed measurement.
    if(!ball)return;
    if(Math.hypot(ball.x-last.ball[0],ball.y-last.ball[1])>1)this.velocity=[(ball.x-last.ball[0])/age,(ball.y-last.ball[1])/age];
    this.points.push({time:current.time,ball:[ball.x,ball.y],ball_radius_px:Math.sqrt(ball.area/Math.PI),ball_seg:this.segment,ball_state:'det'});
    this.points=this.points.filter(p=>current.time-p.time<1);
  }
  seed(annotation){
    if(annotation.primary_view?.accepted===false && !annotation.ball_independent){this.enabled=false;this.tracking=false;this.points=[];return;}
    if(!annotation.ball || annotation.ball_state!=='det' || !this.frames.length)return;
    if(this.lastSeed!=null && annotation.time<=this.lastSeed+1e-6)return;
    this.backendSamples=this.backendSamples.filter(p=>annotation.time-p.time<.4 && p.ball_seg===annotation.ball_seg && p.time<annotation.time);
    this.backendSamples.push(annotation);
    let index=0;for(let i=1;i<this.frames.length;i++)if(Math.abs(this.frames[i].time-annotation.time)<Math.abs(this.frames[index].time-annotation.time))index=i;
    const frame=this.frames[index];if(Math.abs(frame.time-annotation.time)>.035)return;
    this.lastSeed=annotation.time;
    const old=this.points.find(p=>Math.abs(p.time-frame.time)<.02);
    if(this.tracking && old && this.backendSegment===annotation.ball_seg && Math.hypot(old.ball[0]-annotation.ball[0],old.ball[1]-annotation.ball[1])<6){this.seedTime=annotation.time;return;}
    const reference=this.backendSegment===annotation.ball_seg ? this.profile : null;
    this.backendSegment=annotation.ball_seg;this.segment++;this.enabled=true;this.tracking=false;this.velocity=[0,0];
    this.seedTime=annotation.time;
    const previous=this.frames[index-1] || frame;
    const [x,y]=annotation.ball,left=Math.max(0,Math.floor(x-24)),top=Math.max(0,Math.floor(y-24));
    const w=Math.min(48,this.width-left),h=Math.min(48,this.height-top);
    const now=this.read(frame.surface.canvas,left,top,w,h,0),before=this.read(previous.surface.canvas,left,top,w,h,1);
    const radius=annotation.ball_radius_px;
    const tiny=Number.isFinite(radius) && radius<=1.8;
    const area=Number.isFinite(radius) && radius>0 ? Math.max(1,Math.PI*radius*radius) : Math.max(4,8*(Math.max(this.width,this.height)/1080)**2);
    const profile=findMovingBall(now,before,annotation.ball,{radius:tiny?7:12,expectedArea:tiny?Math.min(4,area):area,expectedColor:reference?.color,maxSpan:24,requireMotion:false,allowTiny:tiny});
    if(!profile){this.points=[];return;}
    const white=Math.min(...profile.color)>.43;
    if(white && (annotation.players || []).some(p=>{const [a,b,c,d]=p.bbox;return a<=profile.x && profile.x<=c && b<=profile.y && profile.y<=d;})){this.points=[];return;}
    this.profile=profile;this.tracking=true;
    const prior=this.backendSamples.at(-2);
    if(prior && annotation.time>prior.time){const dt=annotation.time-prior.time;this.velocity=[(annotation.ball[0]-prior.ball[0])/dt,(annotation.ball[1]-prior.ball[1])/dt];}
    this.points=[{time:frame.time,ball:[profile.x,profile.y],ball_radius_px:Math.sqrt(profile.area/Math.PI),ball_seg:this.segment,ball_state:'det'}];
    for(let i=index+1;i<this.frames.length && this.tracking;i++)this.follow(this.frames[i-1],this.frames[i]);
  }
  observations(time){
    const points=this.trail(time);
    if(!points?.length || time-points.at(-1).time>.022)return [];
    return points.filter(p=>time-p.time<.4).slice(-24).map(p=>[p.time,...p.ball]);
  }
  trail(time){
    if(!this.enabled)return null;
    const past=this.points.filter(p=>p.time<=time+1e-5 && time-p.time<.35);
    if(!past.length || time-past.at(-1).time>.1)return [];
    let first=past.length-1;while(first>0 && past[first].time-past[first-1].time<.14 && past[first].ball_seg===past[first-1].ball_seg)first--;
    return past.slice(first);
  }
}
