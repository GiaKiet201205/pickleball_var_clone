// Uploaded-video playback follows the *received, settled* annotation prefix.
// Startup and refill are bounded in source-video seconds, not movie length or
// the GPU's estimated throughput. Frame inference continues independently.
export function progressivePlaybackState({duration,ready,position=0,started=false,completed=false,initialBuffer=10,resumeBuffer=5}){
  const remaining=Number.isFinite(duration)&&duration>0?Math.max(0,duration-position):Infinity;
  const ahead=Math.max(0,ready-position);
  const required=Math.min(remaining,started?resumeBuffer:initialBuffer);
  return {ahead,required,canStart:completed || (remaining>0 && ahead>=required-1e-5)};
}

export class ProgressivePlayback {
  constructor(video,onState=()=>{},{initialBuffer=10,resumeBuffer=5,autoPlay=true,continuous=false,adaptive=false,minRate=.25,maxRate=1}={}){
    this.video=video;this.onState=onState;
    this.initialBuffer=initialBuffer;this.resumeBuffer=resumeBuffer;this.continuous=continuous;this.adaptive=adaptive;this.minRate=minRate;this.maxRate=maxRate;
    this.lastReadySample=null;this.analysisRate=null;this.rateTarget=null;
    this.ready=0;this.completed=false;this.wantsPlay=autoPlay;this.started=false;
    this.waiting=false;this.failed=false;this.blocked=false;this.active=true;
    this.holdPending=0;this.playToken=0;this.playPending=false;
    this.clamping=false;this.underflow=false;
    this.play=()=>{
      if(!this.active || video.paused)return;
      this.wantsPlay=true;this.blocked=false;this.tick();
    };
    this.pause=()=>{
      // HTMLMediaElement dispatches pause asynchronously. An internal pause
      // at the AI watermark must never be interpreted as a user pause.
      if(this.holdPending>0){this.holdPending--;return;}
      if(!video.paused)return; // an old event after playback resumed
      this.wantsPlay=false;this.waiting=false;this.invalidatePlay();this.publish();
    };
    this.seek=()=>{if(!this.clamping)this.tick();};
    this.ended=()=>{
      this.wantsPlay=false;this.waiting=false;this.invalidatePlay();this.publish();
    };
    for(const [name,fn] of this.listeners())video.addEventListener(name,fn);
  }
  listeners(){return [['play',this.play],['pause',this.pause],['timeupdate',this.seek],['seeking',this.seek],
    ['loadedmetadata',this.seek],['durationchange',this.seek],['ratechange',this.seek],['ended',this.ended]];}
  state(){
    const s=progressivePlaybackState({duration:this.video.duration,ready:this.ready,position:this.video.currentTime,
      started:this.started,completed:this.completed,initialBuffer:this.initialBuffer,resumeBuffer:this.resumeBuffer});
    return {...s,canStart:!this.failed && s.canStart,started:this.started,waiting:this.waiting,
      wantsPlay:this.wantsPlay,blocked:this.blocked,failed:this.failed,completed:this.completed,underflow:this.underflow,rate:this.video.playbackRate || 1};
  }
  publish(){if(this.active)this.onState(this.state());}
  invalidatePlay(){this.playToken++;this.playPending=false;}
  hold(){
    if(this.video.paused)return;
    this.invalidatePlay();this.holdPending++;this.video.pause();
  }
  ensurePlaying(){
    if(!this.video.paused || this.playPending)return;
    const token=++this.playToken;this.playPending=true;
    const rejected=error=>{
      if(!this.active || token!==this.playToken)return;
      this.playPending=false;
      // A browser can block autoplay even for muted video. Offer a manual
      // start rather than repeatedly sending rejected play() requests.
      if(error?.name!=='AbortError'){
        this.blocked=true;this.wantsPlay=false;this.waiting=false;
      }
      this.publish();
    };
    try{
      const pending=this.video.play();
      Promise.resolve(pending).then(()=>{
        if(this.active && token===this.playToken){
          this.playPending=false;this.publish();
        }
      },rejected);
    }catch(error){rejected(error);}
  }
  requestPlay(){
    if(this.failed)return;
    if(this.completed && this.video.ended)this.video.currentTime=0;
    this.blocked=false;this.wantsPlay=true;this.waiting=true;this.tick();
  }
  requestPause(){
    this.wantsPlay=false;this.waiting=false;this.invalidatePlay();this.hold();this.publish();
  }
  update(ready,completed=false){
    const next=Math.max(0,Number.isFinite(ready)?ready:0);
    const now=Date.now()/1000;
    if(this.adaptive && !completed){
      if(this.lastReadySample && next>this.lastReadySample.ready+.02){
        const elapsed=now-this.lastReadySample.time;
        if(elapsed>=.15){
          const measured=(next-this.lastReadySample.ready)/elapsed;
          if(Number.isFinite(measured) && measured>0 && measured<10)
            this.analysisRate=this.analysisRate==null?measured:.65*this.analysisRate+.35*measured;
          this.lastReadySample={ready:next,time:now};
        }
      } else if(!this.lastReadySample || next<this.lastReadySample.ready){
        this.lastReadySample={ready:next,time:now};
      }
    }
    this.ready=next;this.completed=completed;this.tick();
  }
  adaptRate(ahead){
    if(!this.adaptive || this.completed)return;
    // Rate is measured in source seconds per wall second. Preserve a safety
    // buffer, and never allow playback to outrun the settled AI watermark.
    const inferred=this.analysisRate ?? this.minRate;
    const safety=ahead<1 ? .55 : ahead<2 ? .72 : ahead<4 ? .85 : .96;
    const target=Math.max(this.minRate,Math.min(this.maxRate,inferred*safety));
    if(this.rateTarget==null || Math.abs(this.rateTarget-target)>.035){
      this.rateTarget=target;
      this.video.playbackRate=target;
    }
  }
  tick(){
    if(!this.active)return;
    const v=this.video;
    if(this.failed){this.hold();this.publish();return;}
    if(this.completed){
      const resume=this.waiting || !this.started;
      this.waiting=false;
      if(this.wantsPlay && !v.ended && resume){this.ensurePlaying();if(!v.paused)this.started=true;}
      this.publish();return;
    }
    // Experimental continuous playback: after initial buffering, let the
    // source video run at its natural speed even if inference falls behind.
    // Consumers must hide annotations beyond the ready watermark.
    if(this.continuous && this.started){
      this.underflow=v.currentTime>this.ready+.04;
      this.waiting=false;
      if(this.wantsPlay && v.paused)this.ensurePlaying();
      this.publish();
      return;
    }
    this.underflow=false;
    this.adaptRate(Math.max(0,this.ready-v.currentTime));
    // Do not seek beyond the settled prefix, even by using native controls.
    // Normal playback stops a little *before* the watermark; only an actual
    // overshoot (e.g. seek or throttled tab) requires correcting position.
    const margin=Math.max(.08,.25*Math.max(.25,v.playbackRate || 1));
    if(v.currentTime>this.ready+.001){
      this.hold();this.clamping=true;
      try{v.currentTime=Math.max(0,this.ready-.04);}finally{this.clamping=false;}
      if(this.wantsPlay)this.waiting=true;
    }
    if(!this.wantsPlay){this.waiting=false;this.publish();return;}
    const s=this.state();
    // Hysteresis: after underflow, wait for a fresh chunk instead of
    // playing a fraction of a second on every polling response.
    if(((!this.started || this.waiting) && !s.canStart) || s.ahead<=margin){
      this.waiting=true;this.hold();this.publish();return;
    }
    const resume=this.waiting || !this.started;
    this.waiting=false;
    if(resume)this.ensurePlaying();
    if(!v.paused)this.started=true;
    this.publish();
  }
  fail(){this.failed=true;this.wantsPlay=false;this.waiting=false;this.invalidatePlay();this.hold();this.publish();}
  destroy(){this.active=false;this.invalidatePlay();for(const [name,fn] of this.listeners())this.video.removeEventListener(name,fn);}
}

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
