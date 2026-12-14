// The source clock owns playback. This sender never pauses/seeks a video.
export function frameSocketUrl(base) {
  const url=new URL('/api/live',base);url.protocol=url.protocol==='https:'?'wss:':'ws:';return url.toString();
}
export function packFrame(header,jpeg) {
  const json=new TextEncoder().encode(JSON.stringify(header)),data=new Uint8Array(jpeg);
  const packet=new Uint8Array(4+json.length+data.length);
  new DataView(packet.buffer).setUint32(0,json.length,true);packet.set(json,4);packet.set(data,4+json.length);return packet.buffer;
}
export function upsertAnnotation(items,item) {
  let lo=0,hi=items.length;
  while(lo<hi){const mid=(lo+hi)>>>1;if(items[mid].time<item.time-1e-5)lo=mid+1;else hi=mid;}
  const next=items.slice();if(next[lo] && Math.abs(next[lo].time-item.time)<1e-5)next[lo]=(item.epoch!=null && next[lo].epoch!=null && item.epoch!==next[lo].epoch) ? item : {...next[lo],...item};else next.splice(lo,0,item);
  return next;
}
export function mergeStreamEvents(committed,delta,preview) {
  const stable=committed.slice();
  for(const e of delta)if(!stable.some(x=>x.type===e.type && x.player_label===e.player_label && Math.abs(x.t-e.t)<.12))stable.push(e);
  stable.sort((a,b)=>a.t-b.t);
  const events=[...stable,...preview.filter(e=>!stable.some(x=>x.type===e.type && x.player_label===e.player_label && Math.abs(x.t-e.t)<.12))].sort((a,b)=>a.t-b.t);
  return {committed:stable,events};
}
export class FrameStreamClient {
  constructor({url,camera,mode,source='camera',onResult=()=>{},onStatus=()=>{},socketFactory=u=>new WebSocket(u),encode=null,ballObservations=()=>[],maxInFlight=1,latestOnly=false,now=()=>performance.now()}) {
    Object.assign(this,{url,camera,mode,source,onResult,onStatus,socketFactory,now,ballObservations});
    this.socket=null;this.ready=false;this.busy=false;this.closed=false;this.epoch=0;this.sequence=0;this.lastTime=-1;this.lastSentTime=-1;
    this.maxInFlight=Math.max(1,Math.min(2,maxInFlight));this.pending=new Map();this.encoding=0;
    this.skipped=0;this.previousTime=null;this.intervals=[];
    this.latestOnly=latestOnly;this.queued=null;
    let canvas;
    this.encode=encode || (video=>new Promise((resolve,reject)=>{
      canvas ||= document.createElement('canvas');canvas.width=video.videoWidth;canvas.height=video.videoHeight;
      canvas.getContext('2d').drawImage(video,0,0);
      canvas.toBlob(async blob=>{try{if(!blob)throw new Error('Không lấy được khung hình.');resolve(await blob.arrayBuffer());}catch(e){reject(e);}},'image/jpeg',.92);
    }));
  }
  connect() {
    if(this.closed || this.socket)return;
    this.onStatus({state:'connecting'});
    const socket=this.socketFactory(this.url);this.socket=socket;
    socket.onopen=()=>socket.send(JSON.stringify({type:'start',camera:this.camera,mode:this.mode,source:this.source}));
    socket.onmessage=event=>{
      if(this.closed)return;
      let message;try{message=JSON.parse(event.data);}catch{return;}
      if(message.type==='ready'){this.ready=true;this.onStatus({state:'ready',id:message.id});return;}
      if(message.type==='error'){this.pending.clear();this.queued=null;this.busy=false;this.onStatus({state:'error',message:message.message});return;}
      if(message.type==='scene_result'){
        if(message.epoch===this.epoch && !message.ignored)this.onResult(message);
        return;
      }
      if(message.type==='scene_error'){this.onStatus({state:'scene_error',message:message.message});return;}
      if(message.type==='frame_result'){
        const sentAt=this.pending.get(message.sequence);this.pending.delete(message.sequence);
        this.busy=this.pending.size+this.encoding>=this.maxInFlight;
        if(message.epoch!==this.epoch){this.drainLatest();return;} // Ignore delayed inference before a seek.
        if(!message.ignored)this.onResult({...message,client_skipped_frames:this.skipped,round_trip_ms:this.now()-(sentAt ?? this.now())});
        this.drainLatest();
      }
    };
    socket.onerror=()=>this.onStatus({state:'error',message:'Không kết nối được AI trực tiếp.'});
    socket.onclose=()=>{this.ready=false;this.queued=null;this.pending.clear();this.busy=false;if(!this.closed)this.onStatus({state:'error',message:'Kết nối AI đã đóng. Bấm bắt đầu phiên mới để kết nối lại.'});};
  }
  seek() {this.queued=null;this.epoch++;this.lastTime=-1;this.lastSentTime=-1;this.previousTime=null;this.intervals=[];}
  // One inference in flight, one replaceable encoded frame, one encoder.
  // No queue of stale frames can accumulate on the server.
  drainLatest(){
    if(!this.latestOnly || !this.ready || this.closed || this.pending.size || !this.queued)return false;
    const {video,header,jpeg}=this.queued;this.queued=null;
    if(video.paused || video.ended || video.seeking || header.epoch!==this.epoch || header.time<=this.lastSentTime)return false;
    if(video.currentTime-header.time>.25){this.skipped++;return false;}
    try{this.lastSentTime=header.time;header.sequence=++this.sequence;this.pending.set(header.sequence,this.now());this.socket.send(packFrame(header,jpeg));return true;}
    catch(error){this.pending.delete(header.sequence);this.onStatus({state:'error',message:error.message});return false;}
  }
  async submit(video,metadata={}) {
    if(this.closed || video.paused || video.ended || video.seeking || !video.videoWidth)return false;
    this.connect();
    const t=metadata.mediaTime ?? video.currentTime;
    if(this.previousTime!==null && t>this.previousTime && t-this.previousTime<.2){this.intervals.push(t-this.previousTime);if(this.intervals.length>12)this.intervals.shift();}
    this.previousTime=t;
    if(!this.ready)return false;
    if(this.latestOnly ? this.encoding>0 : this.busy){this.skipped++;return false;}
    if(t===this.lastTime)return false;
    this.encoding++;this.busy=this.pending.size+this.encoding>=this.maxInFlight;
    const epoch=this.epoch;this.lastTime=t;
    try {
      const ballPixels=this.ballObservations(t);
      const jpeg=await this.encode(video);
      if(this.closed || epoch!==this.epoch || video.paused || video.seeking){return false;}
      // Encoders may finish out of order. Do not send a stale frame after a newer one.
      if(t<=this.lastSentTime){this.skipped++;return false;}
      const delta=this.intervals.length ? [...this.intervals].sort((a,b)=>a-b)[this.intervals.length>>>1] : 1/30;
      const fps=Math.min(120,Math.max(1,Math.round(1/delta)));
      const header={time:t,fps,epoch,sequence:0};
      if(ballPixels?.length)header.ball_pixels=ballPixels;
      if(this.latestOnly){
        if(this.queued)this.skipped++;
        this.queued={video,header,jpeg};this.drainLatest();return true;
      }
      this.lastSentTime=t;header.sequence=++this.sequence;
      this.pending.set(header.sequence,this.now());this.socket.send(packFrame(header,jpeg));return true;
    }catch(error){this.onStatus({state:'error',message:error.message});return false;}
    finally {this.encoding--;this.busy=this.pending.size+this.encoding>=this.maxInFlight;}
  }
  close(){this.closed=true;this.ready=false;this.queued=null;this.socket?.close();this.socket=null;}
}
