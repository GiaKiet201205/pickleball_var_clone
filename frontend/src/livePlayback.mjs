// Bound startup latency; throughput is diagnostic, never a playback gate.
export function continuousStartLead(duration,rate,minimum=10){
  return Number.isFinite(duration) && duration>0 ? Math.min(duration,minimum) : minimum;
}

// Follow the event watermark, never render a future ball or run ahead of AI.
export class LivePlayback {
  constructor(video,onBuffer=()=>{},{initialBuffer=.15,resumeBuffer=.15,continuous=false}={}) {
    this.video=video;this.onBuffer=onBuffer;this.ready=0;this.processing=true;
    this.wantsPlay=!video.paused;this.buffering=false;this.internalPause=false;
    this.initialBuffer=initialBuffer;this.resumeBuffer=resumeBuffer;this.started=false;
    this.continuous=continuous;this.underflow=false;
    this.play=()=>{
      this.wantsPlay=true;
      // Native Play is an explicit override of the startup buffer. Programmatic
      // Play is issued only after the threshold and also enters this state.
      if(this.continuous){this.started=true;this.setBuffer(false);}
      this.tick();
    };
    this.pause=()=>{if(!this.internalPause){this.wantsPlay=false;this.setBuffer(false);}this.internalPause=false;};
    this.seek=()=>this.tick();
    video.addEventListener('play',this.play);video.addEventListener('pause',this.pause);
    video.addEventListener('timeupdate',this.seek);video.addEventListener('seeking',this.seek);
  }
  requestPlay(){this.wantsPlay=true;this.tick();}
  playNow(){
    if(!this.continuous){this.requestPlay();return;}
    this.wantsPlay=true;
    if(this.video.paused)this.video.play()?.catch(()=>{this.wantsPlay=false;});
    else this.play();
  }
  setBuffer(value) {if(this.buffering!==value){this.buffering=value;this.onBuffer(value);}}
  update(ready,processing) {this.ready=Math.max(0,Number.isFinite(ready)?ready:0);this.processing=processing;this.tick();}
  tick() {
    const v=this.video;
    if(!this.processing) {
      const resume=this.buffering && this.wantsPlay;
      this.setBuffer(false);
      if(resume && v.paused)v.play()?.catch(()=>{this.wantsPlay=false;});
      return;
    }
    if(this.continuous && this.started){
      // Do not stutter or rewind the video if hardware slows unexpectedly.
      // Missing overlay data must not be presented as a current measurement.
      this.underflow=v.currentTime>this.ready+.04;
      this.setBuffer(false);
      return;
    }
    if(!this.continuous && v.currentTime>this.ready+.025) {
      // Clamp only while AI is running. VAR and finished-video seeking remain free.
      v.currentTime=Math.max(0,this.ready-.04);
    }
    const available=this.ready-v.currentTime;
    const waitingForStart=!this.started && available+1e-5<this.initialBuffer;
    if(this.wantsPlay && (waitingForStart || available<=.06)) {
      this.setBuffer(true);
      if(!v.paused){this.internalPause=true;v.pause();}
    } else if(this.wantsPlay && (this.buffering || v.paused) && available>=(this.started?this.resumeBuffer:this.initialBuffer)) {
      this.started=true;this.setBuffer(false);
      if(v.paused)v.play()?.catch(()=>{this.wantsPlay=false;});
    } else if(this.wantsPlay && !v.paused) {this.started=true;}
  }
  destroy() {
    this.video.removeEventListener('play',this.play);this.video.removeEventListener('pause',this.pause);
    this.video.removeEventListener('timeupdate',this.seek);this.video.removeEventListener('seeking',this.seek);
  }
}

export function visibleEvent(events,time,duration=.45) {
  let low=0,high=events.length;
  while(low<high) {const mid=(low+high)>>>1;if((events[mid].ground_time??events[mid].t)<=time)low=mid+1;else high=mid;}
  const event=events[low-1];
  return event && time-(event.ground_time??event.t)<duration ? event : null;
}

export function touchesThrough(events,time,players) {
  const counts=new Map();
  for(const event of events) {
    if(event.t>time+.005)break;
    if(event.type==='hit' && event.player_label)counts.set(event.player_label,(counts.get(event.player_label)||0)+1);
  }
  return players.map(p=>({...p,hit_count:counts.get(p.id)||0}));
}
