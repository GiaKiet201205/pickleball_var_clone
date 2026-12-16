// Only short, backend-bracketed interpolation joins measured flight.
function isTrailPoint(item) {
  return item.ball_state==='det' || item.ball_state==='interp' && item.ball_bracketed===true;
}

export function ballRingRadius(radiusPx,fit,ratio=1) {
  return Number.isFinite(radiusPx) && radiusPx>0 && fit>0 ? radiusPx*fit+.5*ratio : null;
}

export function defaultInCalls(calls, markers) {
  const result=calls.slice();
  for(const marker of markers){
    if(marker.type!=='bounce' || marker.result_kind!=='contact_review_marker' || !Number.isFinite(marker.t) ||
       !Array.isArray(marker.image_xy) || marker.image_xy.length!==2 || !marker.image_xy.every(Number.isFinite))continue;
    if(result.some(call=>call.frame===marker.frame && call.source===marker.source))continue;
    result.push({...marker,verdict:'IN',decision_code:1,result_kind:'single_camera_estimate',
      decision_method:'user_default_in',rule_reason:'default_in',estimated:true});
  }
  return result.sort((a,b)=>a.t-b.t);
}

export function contactBoundsVerdict(point,corners) {
  if(!Array.isArray(point) || point.length!==2 || !point.every(Number.isFinite) ||
      !Array.isArray(corners) || corners.length!==4 || corners.some(p=>!Array.isArray(p) || p.length!==2 || !p.every(Number.isFinite)))return null;
  let area=0,inside=false;
  const [x,y]=point;
  for(let i=0,j=corners.length-1;i<corners.length;j=i++){
    const [ax,ay]=corners[j],[bx,by]=corners[i];
    area+=ax*by-bx*ay;
  }
  if(Math.abs(area)<.002)return null;
  for(let i=0,j=corners.length-1;i<corners.length;j=i++){
    const [ax,ay]=corners[j],[bx,by]=corners[i];
    const cross=(x-ax)*(by-ay)-(y-ay)*(bx-ax);
    if(Math.abs(cross)<=1e-4*Math.max(1,Math.hypot(bx-ax,by-ay)) &&
        x>=Math.min(ax,bx)-1e-4 && x<=Math.max(ax,bx)+1e-4 && y>=Math.min(ay,by)-1e-4 && y<=Math.max(ay,by)+1e-4)return 'IN';
    if((ay>y)!==(by>y) && x<(bx-ax)*(y-ay)/(by-ay)+ax)inside=!inside;
  }
  return inside ? 'IN' : 'OUT';
}

export function resultLandingCalls(result) {
  if(result?.meta?.verified_buffered_calls){
    return (result.landing_estimates || []).filter(e=>e.result_kind==='single_camera_estimate' && ['confirmed','estimated'].includes(e.ground_contact) && isBinaryLandingCall(e)).sort((a,b)=>a.t-b.t);
  }
  const calls=(result?.landing_estimates || []).filter(call=>call.decision_method!=='user_default_in').map(call=>({...call}));
  const markers=[...(result?.contact_markers || []),...(result?.landing_estimates || []).filter(call=>call.decision_method==='user_default_in')];
  const snapshots=Object.entries(result?.court_projections || {}).map(([f,p])=>({frame:Number(f),corners:p?.corners,scene_id:p?.scene_id}));
  if(!snapshots.length)for(const a of result?.annotations || [])snapshots.push({frame:a.frame,corners:a.court_corners,scene_id:a.scene_id,accepted:a.primary_view?.accepted});
  snapshots.sort((a,b)=>a.frame-b.frame);
  for(const marker of markers){
    if(marker.type!=='bounce' || !Number.isFinite(marker.t) || calls.some(call=>call.frame===marker.frame && call.source===marker.source))continue;
    const frame=marker.frame_exact ?? marker.frame;
    const spans=result?.meta?.analysis_spans;
    const span=spans?.length ? spans.find(s=>s.start<=frame && frame<=s.end) : null;
    if(spans?.length && !span || span && marker.scene_id!=null && marker.scene_id!==span.scene_id)continue;
    let lo=0,hi=snapshots.length;
    while(lo<hi){const mid=(lo+hi)>>>1;if(snapshots[mid].frame<=frame)lo=mid+1;else hi=mid;}
    let verdict=null;
    for(let i=lo-1;i>=0 && (!span || snapshots[i].frame>=span.start);i--){
      const s=snapshots[i];
      if(s.accepted===false)break;
      if(marker.scene_id!=null && s.scene_id!=null && marker.scene_id!==s.scene_id)break;
      verdict=contactBoundsVerdict(marker.image_xy,s.corners);
      if(verdict)break;
    }
    if(verdict)calls.push({...marker,verdict,decision_code:verdict==='IN'?1:2,result_kind:'single_camera_estimate',
      decision_method:'detected_court_bounds',rule_reason:verdict==='IN'?'inside_court':'outside_court',estimated:true,needs_review:false});
  }
  return calls.filter(call=>[1,2].includes(call.decision_code) && ['IN','OUT'].includes(call.verdict)).sort((a,b)=>a.t-b.t);
}

// A frame remains on screen from its PTS until the next frame's PTS.
// Nearest-neighbour selection can draw the NEXT frame before it is displayed.
export function annotationAt(annotations, time) {
  if (!annotations.length || !Number.isFinite(time)) return null;
  const epsilon = 1e-5;
  let low = 0, high = annotations.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (annotations[middle].time <= time + epsilon) low = middle + 1;
    else high = middle;
  }
  const index = low - 1;
  if (index < 0) return null;
  const selected = annotations[index];
  const next=annotations[index+1];
  if(selected.transport==='frames' && selected.ball_state==='det' && next?.ball_state==='det' &&
      selected.ball && next.ball && next.time>selected.time && next.time-selected.time<=Math.min(.10,3/(selected.fps || 30)) &&
      selected.ball_seg===next.ball_seg && selected.epoch===next.epoch &&
      selected.primary_view?.scene_id===next.primary_view?.scene_id && time<next.time &&
      selected.primary_view?.accepted!==false && next.primary_view?.accepted!==false){
    const fraction=(time-selected.time)/(next.time-selected.time);
    return {...selected,time,ball:selected.ball.map((v,i)=>v+(next.ball[i]-v)*fraction),
      ball_state:time>selected.time+epsilon ? 'interp':'det',ball_bracketed:true,display_only:true};
  }
  const duration = selected.transport==='frames' ? Math.min(.2,next ? next.time-selected.time : .2) : next && next.frame===selected.frame+1 ? next.time-selected.time : 1 / (selected.fps || 30);
  // A missing interval must not leave an old ring on screen.
  if (time - selected.time >= duration + .002) return null;
  return selected;
}

// requestVideoFrameCallback gives the presented frame PTS. Allow small
// decoder rounding error, but never reuse a preceding measurement or draw
// an interpolated/predicted point as a ring on a different frame.
export function presentedBallAt(annotations,time) {
  if(!annotations.length || !Number.isFinite(time))return null;
  let lo=0,hi=annotations.length;
  while(lo<hi){const mid=(lo+hi)>>>1;if(annotations[mid].time<time)lo=mid+1;else hi=mid;}
  const candidates=[annotations[lo-1],annotations[lo]].filter(Boolean);
  candidates.sort((a,b)=>Math.abs(a.time-time)-Math.abs(b.time-time));
  const a=candidates[0];
  if(!a || Math.abs(a.time-time)>.45/(a.fps || 30) ||
     a.primary_view?.accepted===false && !a.ball_independent ||
     (a.ball_state!=='det' && a.ball_ring_source!=='verified_pixels') || !(a.ball_ring || a.ball))return null;
  return a;
}

// Only measured history from this rally; seeking and missing detections cannot
// join unrelated positions or extend a guessed flight across an occlusion.
export function currentLiveBall(annotations,time,pixelPath) {
  const px=pixelPath?.at(-1);
  if(px?.ball && px.time<=time+1e-5 && time-px.time<=.04)return px;
  let lo=0,hi=annotations.length;
  while(lo<hi){const mid=(lo+hi)>>>1;if(annotations[mid].time<=time+1e-5)lo=mid+1;else hi=mid;}
  const epoch=annotations[lo-1]?.epoch;
  for(let i=lo-1;i>=0 && time-annotations[i].time<=.12;i--){
    const a=annotations[i];
    if(a.epoch!==epoch || a.court_scene_reset)return null;
    if(!Object.prototype.hasOwnProperty.call(a,'ball'))continue;
    if(!a.ball || a.ball_state!=='det')return null;
    return time-a.time<=Math.min(.04,1.1/(a.fps||30)) ? a : null;
  }
  return null;
}

export function ballTrail(annotations, time, duration = .28) {
  let low=0,high=annotations.length;
  while(low<high){const mid=(low+high)>>>1;if(annotations[mid].time<=time+1e-5)low=mid+1;else high=mid;}
  let index=low-1;
  const latest=annotations[index];
  if(latest?.primary_view?.accepted===false && !latest.ball_independent)return [];
  const streaming=latest?.transport==='frames';
  if(latest?.live_v2){
    // Display only the recently measured trail, not a forecast or fabricated
    // detection. Keep it visible briefly even when inference results arrive late.
    while(index>=0 && time-annotations[index].time<=.45 && (!annotations[index].ball || !isTrailPoint(annotations[index])))index--;
    const current=annotations[index];
    if(!current?.ball || !isTrailPoint(current) || time-current.time>.45 || current.epoch!==latest.epoch || current.primary_view?.scene_id!==latest.primary_view?.scene_id)return [];
    const path=[];let previous=current;
    for(let i=index;i>=0 && path.length<24;i--){
      const item=annotations[i];
      if(current.time-item.time>.5 || item.epoch!==current.epoch || item.primary_view?.scene_id!==current.primary_view?.scene_id || previous.time-item.time>.20)break;
      if(!item.ball || !isTrailPoint(item))continue;
      if(item.ball_seg!==current.ball_seg)break;
      path.push(item);previous=item;
    }
    return path.reverse();
  }
  if(streaming){
    duration=Math.max(duration,.35);
    // Keep measured history visible while the next inference arrives. It is
    // a fading past trail, never a prediction of the current ball position.
    while(index>=0 && !annotations[index].ball && time-annotations[index].time<.2)index--;
  }
  const current=streaming ? annotations[index] : annotationAt(annotations,time);
  if(!current?.ball || current.ball_state && !isTrailPoint(current) || streaming && time-current.time>.2)return [];
  low=index+1;
  const points=[];
  let previous=current;
  for (let i=low-1;i>=0 && points.length<24;i--) {
    const item=annotations[i];
    if (current.time-item.time>duration || !item.ball ||
        item.ball_state && !isTrailPoint(item) ||
        item.ball_seg!==current.ball_seg || previous.time-item.time>(item.transport==='frames' ? Math.min(.2,1.6/(item.sample_fps || 30)) : 1.6/(item.fps || 30))) break;
    points.push(item);
    previous=item;
  }
  return points.reverse();
}

// Player identity may survive a brief detector miss. Ball positions never use
// this hold: their validity remains tied to the measured source timestamp.
// Hold only the latest valid court briefly between live AI results.
 // Never carry a court through a rejected view or a missing current geometry.
function stableSceneCourtAt(annotations,time,end,epoch) {
  // The slow scene lane is authoritative for the display. Ball results can
  // arrive with older or missing scene context and must not clear the court.
  const candidates=[];
  let latestScene=null;
  for(let i=end;i>=0 && time-annotations[i].time<=4;i--){
    const a=annotations[i];
    if(a.epoch!==epoch)break;
    if(!a.court_scene_sample)continue;
    if(!latestScene)latestScene=a;
    if(a.court_scene_reset || a.court_scene_view?.reason==='alternate_view'){
      if(a.court_scene_view?.accepted!==false && a.court_scene_corners?.length===4)
        candidates.push({...a,court_corners:a.court_scene_corners,court_time:a.time});
      break;
    }
    if(a.court_scene_view?.accepted!==false && a.court_scene_corners?.length===4 &&
      a.court_scene_corners.every(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)))
      candidates.push({...a,court_corners:a.court_scene_corners,court_time:a.time});
    if(candidates.length>=2)break;
  }
  const current=candidates[0];if(!current)return null;
  const previous=candidates[1];
  const start=current.court_display_received_time ?? current.time;
  if(!previous || current.court_scene_view?.scene_id!==previous.court_scene_view?.scene_id || time>=start+.25)return current;
  const weight=Math.max(0,Math.min(1,(time-start)/.25));
  return {...current,court_corners:current.court_corners.map((p,i)=>p.map((v,j)=>previous.court_corners[i][j]+weight*(v-previous.court_corners[i][j])))};
}

export function courtAnnotationAt(annotations,time) {
  let lo=0,hi=annotations.length;
  while(lo<hi){const mid=(lo+hi)>>>1;if(annotations[mid].time<=time+1e-5)lo=mid+1;else hi=mid;}
  const latest=annotations[lo-1];
  if(!latest)return null;
  // Split-lane results always carry an explicit scene sample marker.
  if(latest.court_scene_sample!==undefined || latest.court_split_lane===true)
    return stableSceneCourtAt(annotations,time,lo-1,latest.epoch);
  if(latest.primary_view?.accepted===false ||
      latest.court_corners!==undefined && latest.court_corners?.length!==4)return null;
  const candidates=[];
  for(let i=lo-1;i>=0 && time-annotations[i].time<=2.;i--){
    const item=annotations[i];
    if(item.epoch!==latest.epoch || item.primary_view?.scene_id!==latest.primary_view?.scene_id || item.primary_view?.accepted===false)break;
    if(item.court_corners?.length===4 && time-(item.court_time ?? item.time)<=(item.court_time!=null ? 1.5 : .65))candidates.push(item);
  }
  candidates.sort((a,b)=>(b.court_time ?? b.time)-(a.court_time ?? a.time) ||
    (b.court_display_received_time ?? -Infinity)-(a.court_display_received_time ?? -Infinity));
  const current=candidates[0];if(!current)return null;
  const previous=candidates.find(p=>(p.court_time ?? p.time)<(current.court_time ?? current.time));
  const start=current.court_display_received_time ?? current.court_time ?? current.time;
  if(!previous || time>=start+.25)return current;
  const weight=Math.max(0,Math.min(1,(time-start)/.25));
  return {...current,court_corners:current.court_corners.map((p,i)=>p.map((v,j)=>previous.court_corners[i][j]+weight*(v-previous.court_corners[i][j])))};
}

export function bufferedPeopleAt(annotations,time,index){
  const current=annotations[index];if(!current || current.primary_view?.accepted===false)return null;
  const same=a=>a && a.scene_id===current.scene_id && a.primary_view?.accepted!==false;
  const valid=p=>p.state!=='pred' || p.image_supported===true;
  const before=[],after=[];
  for(let i=index;i>=0 && time-annotations[i].time<=.4;i--){
    if(!same(annotations[i]))break;
    if(annotations[i].player_sample)before.push(annotations[i]);
  }
  for(let i=index+1;i<annotations.length && annotations[i].time-time<=.4;i++){
    if(!same(annotations[i]))break;
    if(annotations[i].player_sample)after.push(annotations[i]);
  }
  const last=before[0],players=[],seen=new Set();
  for(const a of before){
    for(const p of a.players || []){
      if(seen.has(p.id))continue;
      seen.add(p.id);
      if(!valid(p))continue;
      // A missing sample can be bridged by real observations of the SAME
      // track. Never bridge an identity change or a camera cut.
      const next=after.find(s=>(s.players || []).some(q=>q.id===p.id));
      const q=next?.players?.find(other=>other.id===p.id && other.track_id===p.track_id && valid(other));
      if(q && next.time>a.time && next.time-a.time<=.4){
        const fraction=Math.max(0,Math.min(1,(time-a.time)/(next.time-a.time)));
        players.push({...p,bbox:p.bbox.map((x,i)=>x+(q.bbox[i]-x)*fraction)});
      } else if(a===last && time-a.time<=.19)players.push(p);
    }
  }
  return {...current,players};
}

export function peopleAnnotationAt(annotations,time) {
  let low=0,high=annotations.length;
  while(low<high){const mid=(low+high)>>>1;if(annotations[mid].time<=time+1e-5)low=mid+1;else high=mid;}
  const item=annotations[low-1];
  if(!item || item.primary_view?.accepted===false)return null;
  if(item.buffered_file && item.player_sample!==undefined)return bufferedPeopleAt(annotations,time,low-1);
  if(item.transport!=='frames')return annotationAt(annotations,time);
  return time-item.time<=.6 ? item : null;
}


export function stampEventArrivals(events,history,mediaTime,epoch) {
  return events.map(event=>{
    const bucket=Math.round(event.t*10),prefix=`${epoch}:${event.type}:${event.player_label || ''}:`;
    let seen;
    for(let offset=-2;offset<=2;offset++){
      const old=history.get(prefix+(bucket+offset));
      if(old && Math.abs(old.t-event.t)<.15 && (!seen || Math.abs(old.t-event.t)<Math.abs(seen.t-event.t)))seen=old;
    }
    if(!seen){seen={...event,display_received_time:mediaTime,display_epoch:epoch};history.set(prefix+bucket,seen);}
    Object.assign(seen,event);
    return {...event,display_received_time:seen.display_received_time,display_epoch:epoch};
  });
}

// Only publish the two binary labels; uncertainty stays internal.
export function isBinaryLandingCall(e) {
  if(!e || !['IN','OUT'].includes(e.verdict))return false;
  if(e.result_kind==='occluded_contact_estimate')return false;
  if(e.result_kind==='trajectory_landing_estimate')return e.type==='bounce' && e.verdict==='OUT' && e.decision_code===2 && e.ground_contact==='unconfirmed' && Number.isFinite(e.t) && Array.isArray(e.image_xy) && e.image_xy.length===2 && e.image_xy.every(Number.isFinite);
  if(e.result_kind==='trajectory_exit_estimate')return e.type==='trajectory_exit' && e.decision_code===2 && e.verdict==='OUT';
  if(e.result_kind==='single_camera_estimate')return e.type==='bounce' && e.decision_code===(e.verdict==='IN'?1:2);
  return e.decision_code==null || e.decision_code===(e.verdict==='IN'?1:2);
}

export function visibleLineCall(events,time,{live=false,epoch}={}) {
  const eligible=events.filter(isBinaryLandingCall).filter(e=>
    time>=(e.ground_time??e.t) &&
    (e.result_kind==='trajectory_landing_estimate' ||
     e.type==='trajectory_exit' ||
     e.type==='bounce' && (['confirmed','estimated'].includes(e.ground_contact) || e.result_kind==='single_camera_estimate')));
  return eligible.filter(e=>{
    const actual=e.ground_time??e.t;
    const receipt=live && e.display_epoch===epoch ? e.display_received_time : null;
    return time-actual<1.2 || (Number.isFinite(receipt) && time>=receipt && time-receipt<1.2);
  }).sort((a,b)=>(b.ground_time??b.t)-(a.ground_time??a.t))[0] || null;
}


export function liveLandingDisplays(events,history,time,epoch) {
  const calls=Array.from(history.values()).filter(isBinaryLandingCall).filter(e=>e.type==='bounce' && e.verdict && ['confirmed','estimated'].includes(e.ground_contact) && e.display_epoch===epoch && time>=e.display_received_time && time-e.display_received_time<1.2);
  return calls.filter(e=>e.ground_contact==='confirmed' || !events.some(hit=>hit.type==='hit' && Math.abs(hit.t-e.t)<.18 && hit.image_xy && e.image_xy && Math.hypot(hit.image_xy[0]-e.image_xy[0],hit.image_xy[1]-e.image_xy[1])<30));
}

export function mergeLandingDisplays(events,recent) {
  const result=events.slice();
  for(const call of recent)if(!result.some(e=>e.scene_id===call.scene_id && Math.abs((e.ground_time??e.t)-(call.ground_time??call.t))<.15))result.push(call);
  return result.sort((a,b)=>(a.ground_time??a.t)-(b.ground_time??b.t));
}


export function visibleContactMarkers(events,time,sceneId) {
  return events.filter(e=>e.result_kind==='contact_review_marker' && e.type==='bounce' &&
    Number.isFinite(e.t) && time>=e.t && time-e.t<1.2 &&
    (sceneId==null || e.scene_id==null || e.scene_id===sceneId) &&
    Array.isArray(e.image_xy) && e.image_xy.length===2 && e.image_xy.every(Number.isFinite));
}

export function visibleUncalledContacts(markers,calls,time,sceneId) {
  return uncalledContactMarkers(visibleContactMarkers(markers,time,sceneId),calls);
}

export function uncalledContactMarkers(markers,calls) {
  return markers.filter(marker=>marker.type==='bounce' && marker.result_kind==='contact_review_marker' &&
    Number.isFinite(marker.t) && Array.isArray(marker.image_xy) && marker.image_xy.length===2 && marker.image_xy.every(Number.isFinite) &&
    !(calls || []).some(call=>call.frame===marker.frame && call.source===marker.source));
}

export function landingCallLabel(call) {
  if (!isBinaryLandingCall(call)) return '';
  return call.verdict==='IN' ? '1 — IN' : '2 — OUT';
}

 // For sequential files, hold the last valid court only inside the same
 // accepted camera scene. A missing court frame is not a new geometry.
export function bufferedCourtAt(annotations,time){
  const current=annotationAt(annotations,time);
  if(!current || current.primary_view?.accepted===false)return null;
  if(current.court_corners?.length===4)return current;
  let lo=0,hi=annotations.length;
  while(lo<hi){const mid=(lo+hi)>>>1;if(annotations[mid].time<=time+1e-5)lo=mid+1;else hi=mid;}
  for(let i=lo-1;i>=0 && time-annotations[i].time<=1.5;i--){
    const a=annotations[i];
    if(a.scene_id!==current.scene_id || a.primary_view?.accepted===false)break;
    if(a.court_corners?.length===4)return a;
  }
  return null;
}
