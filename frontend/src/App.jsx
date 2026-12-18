import { memo, useEffect, useRef, useState } from "react";
import { analysisClientId,nextAnalysisSequence } from "./analysisSession.mjs";
import { PixelBallTrail } from "./pixelBallTrail.mjs";
import { annotationAt, presentedBallAt, bufferedCourtAt, currentLiveBall, ballTrail, peopleAnnotationAt, courtAnnotationAt, stampEventArrivals, visibleLineCall, liveLandingDisplays, mergeLandingDisplays, isBinaryLandingCall, landingCallLabel, ballRingRadius, resultLandingCalls } from "./overlay.mjs";
import { API_BASE, getHealth, startAnalysis, getAnalysis, cancelAnalysis } from "./api.js";
import { FrameStreamClient,frameSocketUrl,upsertAnnotation,mergeStreamEvents } from "./frameStream.mjs";
import ReplayPanel from "./ReplayPanel.jsx";
import { ProgressivePlayback } from "./livePlayback.mjs";

const COURT_WIDTH = 6.096;
const COURT_LENGTH = 13.411;
const NVZ_START = 4.572;
const NVZ_END = COURT_LENGTH - NVZ_START;
const court = { x: 23, y: 20, width: 214, height: 414 };

function formatTime(seconds) {
  const value = Math.max(0, Math.floor(seconds || 0));
  return `${String(Math.floor(value / 60)).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`;
}

function landingReason(reason) {
  return ({default_in:'Trong sân',two_partners_hit:'Hai đồng đội cùng đánh bóng trong một lần trả',separate_double_hit:'Chạm bóng hai lần bằng hai động tác tách rời',possible_double_hit:'Cần kiểm tra hai lần chạm có cùng một động tác liên tục không',inside_court:'Trong sân hoặc chạm vạch',outside_court:'Ngoài đường biên',trajectory_exit:'Quỹ đạo rời sân · Không thấy điểm chạm',
    serve_kitchen:'Lỗi giao bóng: vào vùng hoặc chạm vạch kitchen',
    wrong_service_court:'Lỗi giao bóng: sai ô chéo đối diện',
    ball_landed_on_hitter_side:'Bóng chưa sang sân đối phương',
    volley_before_required_bounce:'Lỗi đánh volley trước lần nảy bắt buộc',
    double_bounce:'Lỗi không đánh trả trước lần nảy thứ hai'})[reason] || 'Điểm nảy được suy luận từ quỹ đạo';
}

function pointOnCourt(x, y) {
  return {
    x: court.x + (x / COURT_WIDTH) * court.width,
    y: court.y + ((COURT_LENGTH - y) / COURT_LENGTH) * court.height,
  };
}

function CourtHeatmap({ data, mode, relative = false }) {
  const maximum = Math.max(1, ...data.map((cell) => cell.count));
  const nvzTop = pointOnCourt(0, NVZ_END).y;
  const nvzBottom = pointOnCourt(0, NVZ_START).y;
  const netY = pointOnCourt(0, COURT_LENGTH / 2).y;
  const kitchenHeight = nvzBottom - nvzTop;

  return (
    <div className="court-wrap">
      <div className="court-player-label opponent">TEAM B <span>{mode === "singles" ? "P2" : "P3 · P4"}</span></div>
      <svg className="court-svg" viewBox="0 0 260 454" role="img" aria-label="Heatmap di chuyển trên sân pickleball">
        <defs>
          <filter id="heat-blur" x="-80%" y="-80%" width="260%" height="260%">
            <feGaussianBlur stdDeviation="7" />
          </filter>
          <linearGradient id="court-gradient" x1="0" x2="1" y1="0" y2="1">
            <stop offset="0%" stopColor="#388b5a" />
            <stop offset="100%" stopColor="#277447" />
          </linearGradient>
        </defs>
        <rect x={court.x} y={court.y} width={court.width} height={court.height} rx="2" fill="url(#court-gradient)" />
        <rect x={court.x} y={nvzTop} width={court.width} height={kitchenHeight} fill="#b88750" />
        {data.map((cell, index) => {
          const point = pointOnCourt(relative ? cell.x * COURT_WIDTH : cell.x, relative ? cell.y * COURT_LENGTH : cell.y);
          const intensity = Math.min(1, cell.count / maximum);
          return (
            <circle
              key={`${cell.x}-${cell.y}-${index}`}
              cx={point.x}
              cy={point.y}
              r={7 + intensity * 8}
              fill={intensity > 0.65 ? "#f4543c" : intensity > 0.3 ? "#ffd34e" : "#62e7bd"}
              opacity={0.24 + intensity * 0.38}
              filter="url(#heat-blur)"
            />
          );
        })}
        <g fill="none" stroke="#fff" strokeWidth="2">
          <rect x={court.x} y={court.y} width={court.width} height={court.height} />
          <line x1={court.x} x2={court.x + court.width} y1={nvzTop} y2={nvzTop} />
          <line x1={court.x} x2={court.x + court.width} y1={nvzBottom} y2={nvzBottom} />
          <line x1={court.x} x2={court.x + court.width} y1={netY} y2={netY} strokeWidth="3" />
          <line x1={court.x + court.width / 2} x2={court.x + court.width / 2} y1={nvzBottom} y2={court.y + court.height} />
          <line x1={court.x + court.width / 2} x2={court.x + court.width / 2} y1={court.y} y2={nvzTop} />
        </g>
        <text x="130" y="13" textAnchor="middle" className="court-end-label">BASELINE B</text>
        <text x="130" y="450" textAnchor="middle" className="court-end-label">BASELINE A</text>
      </svg>
      <div className="court-player-label home">TEAM A <span>{mode === "singles" ? "P1" : "P1 · P2"}</span></div>
      <div className="heat-legend"><span>Ít di chuyển</span><i /><span>Nhiều</span></div>
    </div>
  );
}

const MemoCourtHeatmap=memo(CourtHeatmap);

function EmptyCourt() {
  return (
    <div className="empty-court">
      <div className="empty-court-icon">↗</div>
      <strong>Heatmap sẽ hiển thị tại đây</strong>
      <span>Phát video hoặc mở camera để xem vùng di chuyển của hai đội.</span>
    </div>
  );
}

function projectCourtMarkings(corners) {
  if (!Array.isArray(corners) || corners.length !== 4 ||
      corners.some(p => !Array.isArray(p) || p.length !== 2 || !p.every(Number.isFinite))) return null;
  // Detector order: far-left, far-right, near-right, near-left.
  const [a,b,c,d]=corners;
  const cross=(p,q,r)=>(q[0]-p[0])*(r[1]-q[1])-(q[1]-p[1])*(r[0]-q[0]);
  const turns=corners.map((p,i)=>cross(p,corners[(i+1)%4],corners[(i+2)%4]));
  if (!turns.every(v=>v>1e-6) && !turns.every(v=>v< -1e-6)) return null;
  // Unit court -> image homography, not linear interpolation of screen edges.
  const dx1=b[0]-c[0],dx2=d[0]-c[0],dx3=a[0]-b[0]+c[0]-d[0];
  const dy1=b[1]-c[1],dy2=d[1]-c[1],dy3=a[1]-b[1]+c[1]-d[1];
  const det=dx1*dy2-dx2*dy1;
  if (Math.abs(det)<1e-8) return null;
  const g=(dx3*dy2-dx2*dy3)/det,h=(dx1*dy3-dx3*dy1)/det;
  if (![1+g,1+h,1+g+h].every(v=>Number.isFinite(v)&&v>1e-8)) return null;
  const project=(u,v)=>{
    const w=1+g*u+h*v;
    return [(a[0]+(b[0]*(1+g)-a[0])*u+(d[0]*(1+h)-a[0])*v)/w,
            (a[1]+(b[1]*(1+g)-a[1])*u+(d[1]*(1+h)-a[1])*v)/w];
  };
  // 15 feet from each baseline: 22-foot half court minus 7-foot kitchen.
  const far=15/44,near=29/44;
  const model=[
    [[0,0],[1,0]],[[1,0],[1,1]],[[1,1],[0,1]],[[0,1],[0,0]],
    [[0,far],[1,far]],[[0,near],[1,near]],
    [[.5,0],[.5,far]],[[.5,near],[.5,1]]
  ];
  return {segments:model.map(s=>s.map(([u,v])=>project(u,v))),
          nodes:[0,far,near,1].flatMap(v=>[0,.5,1].map(u=>project(u,v)))};
}

function drawCourtMarkings(context,corners,fit,offsetX,offsetY,ratio) {
  const marking=projectCourtMarkings(corners);
  if (!marking) return;
  const screen=([x,y])=>[offsetX+x*fit,offsetY+y*fit];
  context.save();
  context.lineCap='round';context.lineJoin='round';context.setLineDash([]);
  context.beginPath();
  for (const [a,b] of marking.segments) {
    context.moveTo(...screen(a));context.lineTo(...screen(b));
  }
  context.strokeStyle='rgba(63,219,255,.9)';context.lineWidth=3*ratio;context.stroke();
  context.strokeStyle='rgba(0,220,255,.95)';context.lineWidth=1.7*ratio;context.stroke();
  for (const point of marking.nodes) {
    context.beginPath();context.arc(...screen(point),2.5*ratio,0,Math.PI*2);
    context.fillStyle='rgba(255,255,255,.95)';context.fill();
    context.strokeStyle='rgba(0,130,160,.7)';context.lineWidth=.7*ratio;context.stroke();
  }
  context.restore();
}

function drawVideoOverlay(canvas, video, annotations, mediaTime = video.currentTime, lineCalls = [], touchEvents = [], live = false, pixelTracker = null) {
  if (!canvas || !video || !video.videoWidth || !video.videoHeight) return;
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(rect.width * ratio);
  const height = Math.round(rect.height * ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, width, height);
  canvas.dataset.trailTime="";canvas.dataset.trailSource="";
  if (!annotations.length) return;
  // Never paint stale AI evidence over video frames beyond the measured
  // prefix. The video may continue playing while analysis catches up.
  const latest = annotations[annotations.length - 1];
  if (latest?.buffered_file && mediaTime > (latest.time ?? 0) + .035) return;
  const annotation = annotationAt(annotations, mediaTime);
  const courtAnnotation=live ? courtAnnotationAt(annotations,mediaTime) : annotation?.buffered_file ? bufferedCourtAt(annotations,mediaTime) : annotation;
  const peopleAnnotation=peopleAnnotationAt(annotations,mediaTime);

  const fit = Math.min(width / video.videoWidth, height / video.videoHeight);
  const offsetX = (width - video.videoWidth * fit) / 2;
  const offsetY = (height - video.videoHeight * fit) / 2;
  if (courtAnnotation?.court_corners?.length===4) {
    drawCourtMarkings(context,courtAnnotation.court_corners,fit,offsetX,offsetY,ratio);
  }
  if (annotation?.primary_view?.accepted===false && !annotation.ball_independent) return;
  for (const player of peopleAnnotation?.players || []) {
    const [x1, y1, x2, y2] = player.bbox;
    const x = offsetX + x1 * fit;
    const y = offsetY + y1 * fit;
    const color = player.team === "B" ? "#62a7ff" : "#ffc84d";
    context.strokeStyle = color;
    // A small numbered dot identifies the player without covering the body.
    const anchorX = offsetX + (x1+x2)/2*fit;
    const anchorY = Math.min(offsetY+video.videoHeight*fit-30*ratio, offsetY+y2*fit+3*ratio);
    context.beginPath();
    context.arc(anchorX,anchorY,2.5*ratio,0,Math.PI*2);
    context.fillStyle=color;
    context.fill();
    const number=player.id.replace(/^P/, "");
    context.font=`700 ${9*ratio}px system-ui, sans-serif`;
    context.lineWidth=2*ratio;
    context.strokeStyle="rgba(0,0,0,.8)";
    context.strokeText(number,anchorX+5*ratio,anchorY+3*ratio);
    context.fillStyle=color;
    context.fillText(number,anchorX+5*ratio,anchorY+3*ratio);
  }

  const pixelPath=pixelTracker?.trail(mediaTime);
  const trail=pixelPath?.length>=2 ? pixelPath : ballTrail(annotations,mediaTime);
  canvas.dataset.trailTime=String(trail.at(-1)?.time ?? '');
  canvas.dataset.trailSource=pixelPath?.length>=2 ? 'pixels' : 'detector';
  context.lineCap="round";
  // Leave the newest ball position clear so the real ball stays visible.
  for (let i=1;i<trail.length;i++) {
    context.beginPath();
    context.moveTo(offsetX+trail[i-1].ball[0]*fit,offsetY+trail[i-1].ball[1]*fit);
    context.lineTo(offsetX+trail[i].ball[0]*fit,offsetY+trail[i].ball[1]*fit);
    const fade=Math.max(0,1-(mediaTime-trail.at(-1).time)/.6);
    context.strokeStyle=`rgba(66,227,194,${(.08+.6*i/trail.length)*fade})`;
    context.lineWidth=(.6+.8*i/trail.length)*ratio;
    context.stroke();
  }
  // A current measurement is distinct from an interpolated/predicted location.
  const ring=live ? currentLiveBall(annotations,mediaTime,pixelPath) : presentedBallAt(annotations,mediaTime);
  const ringRadius=ballRingRadius(ring?.ball_radius_px,fit,ratio);
  const ringPoint=ring?.ball_ring || ring?.ball;
  if(ringRadius!==null && ringPoint && (ring.ball_state==='det' || ring.ball_ring_source==='verified_pixels')){
    const [bx,by]=ringPoint;
    const x=offsetX+bx*fit,y=offsetY+by*fit;
    context.save();context.beginPath();context.arc(x,y,ringRadius,0,Math.PI*2);
    context.strokeStyle='#00ffcf';context.lineWidth=ratio;
    context.stroke();context.restore();
  }
  const visibleCall=lineCalls == null ? ((annotation?.line_call?.ground_confirmed || annotation?.line_call?.ground_estimated) ? annotation.line_call : null) :
    visibleLineCall(lineCalls,mediaTime,{live,epoch:annotations.at(-1)?.epoch});
  canvas.dataset.callTime=visibleCall ? String(visibleCall.ground_time ?? visibleCall.t) : "";
  if (visibleCall && isBinaryLandingCall(visibleCall)) {
    const call={...visibleCall,estimated:visibleCall.estimated ?? (visibleCall.needs_review || visibleCall.line_call_confidence === "estimated")};
    const label=landingCallLabel(call)+(live && call.event_status==='provisional' ? ' · tạm tính' : '');
    context.font=`700 ${14*ratio}px system-ui, sans-serif`;
    const badgeWidth=context.measureText(label).width+16*ratio;
    const badgeY=offsetY+video.videoHeight*fit-60*ratio;
    context.fillStyle="rgba(15,24,19,.85)";
    context.fillRect(offsetX+10*ratio,badgeY,badgeWidth,24*ratio);
    const markColor=call.verdict === "OUT" ? "#ff302b" : "#15e6a0";
    context.fillStyle=call.verdict === "OUT" ? "#ff8d86" : "#76e0a0";
    context.fillText(label,offsetX+18*ratio,badgeY+16*ratio);
    for(const edge of (annotation?.frame===call.frame ? call.paint_edges || [] : [])){
      for(const [key,color] of [['inner','#c855f7'],['outer','#fb923c']]){
        const pts=edge[key];if(!pts || pts.length!==2)continue;
        context.beginPath();context.moveTo(offsetX+pts[0][0]*fit,offsetY+pts[0][1]*fit);
        context.lineTo(offsetX+pts[1][0]*fit,offsetY+pts[1][1]*fit);
        context.strokeStyle=color;context.lineWidth=2*ratio;context.stroke();
      }
    }
    if(call.image_xy){
      const x=offsetX+call.image_xy[0]*fit,y=offsetY+call.image_xy[1]*fit;
      context.save();context.strokeStyle=markColor;context.lineWidth=ratio;
      context.beginPath();context.moveTo(x-4*ratio,y);context.lineTo(x+4*ratio,y);
      context.moveTo(x,y-4*ratio);context.lineTo(x,y+4*ratio);context.stroke();
      context.restore();
    }
  }

}

function VideoWithOverlay({ source, annotations = [], mediaRef, controls = true, analysisPending = false, lineCalls = null, onCourtPoint, touchEvents=[], onMediaTime, mediaStream=null, onVideoFrame, onVideoPlay, onVideoPause, onVideoEnded, onVideoSeek, pixelTrailRef, annotationStore }) {
  const ownVideoRef = useRef(null);
  const videoRef = mediaRef || ownVideoRef;
  const canvasRef = useRef(null);
  const annotationRef = useRef(annotations);
  const presentedTimeRef = useRef(null);
  const lineCallRef = useRef(lineCalls);
  const touchesRef=useRef(touchEvents);touchesRef.current=touchEvents;
  const clockRef=useRef(onMediaTime);clockRef.current=onMediaTime;
  const streamCallback=useRef(onVideoFrame);streamCallback.current=onVideoFrame;
  useEffect(()=>{
    const video=videoRef.current;
    if(mediaStream){video.srcObject=mediaStream;video.play().catch(()=>{});}
    else if(video.srcObject)video.srcObject=null;
    return ()=>{if(mediaStream && video.srcObject===mediaStream)video.srcObject=null;};
  },[mediaStream,videoRef]);
  useEffect(()=>{if(analysisPending)videoRef.current?.pause();},[analysisPending,videoRef]);
  annotationRef.current = annotationStore?.current ?? annotations;
  lineCallRef.current = lineCalls;

  useEffect(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return undefined;
    presentedTimeRef.current = null;
    const pixels=streamCallback.current && pixelTrailRef ? new PixelBallTrail() : null;
    if(pixelTrailRef)pixelTrailRef.current=pixels;
    const draw = () => drawVideoOverlay(canvas, video, annotationStore?.current ?? annotationRef.current,
      presentedTimeRef.current ?? video.currentTime, lineCallRef.current,touchesRef.current,Boolean(streamCallback.current),pixelTrailRef?.current);
    const onTimeUpdate = () => {
      if (!video.requestVideoFrameCallback || video.paused) draw();
    };
    const onSeeked = () => { presentedTimeRef.current = null; draw(); };
    video.addEventListener("loadedmetadata", draw);
    video.addEventListener("timeupdate", onTimeUpdate);
    video.addEventListener("seeked", onSeeked);
    window.addEventListener("resize", draw);
    draw();

    let frameId;
    if (video.requestVideoFrameCallback) {
      const paint = (_, metadata) => {
        presentedTimeRef.current = metadata.mediaTime;
        pixels?.capture(video,metadata.mediaTime);
        const stored=annotationAt(annotationStore?.current ?? annotationRef.current,metadata.mediaTime);
        if(stored?.ball_state==='det')pixels?.seed(stored);
        streamCallback.current?.(video,metadata);clockRef.current?.(metadata.mediaTime);
        drawVideoOverlay(canvas, video, annotationStore?.current ?? annotationRef.current, metadata.mediaTime, lineCallRef.current,touchesRef.current,Boolean(streamCallback.current),pixelTrailRef?.current);
        frameId = video.requestVideoFrameCallback(paint);
      };
      frameId = video.requestVideoFrameCallback(paint);
    } else {
      const paint = () => { pixels?.capture(video,video.currentTime);streamCallback.current?.(video,{mediaTime:video.currentTime});clockRef.current?.(video.currentTime);draw(); frameId = requestAnimationFrame(paint); };
      frameId = requestAnimationFrame(paint);
    }

    return () => {
      if(pixelTrailRef)pixelTrailRef.current=null;
      video.removeEventListener("loadedmetadata", draw);
      video.removeEventListener("timeupdate", onTimeUpdate);
      video.removeEventListener("seeked", onSeeked);
      window.removeEventListener("resize", draw);
      if (frameId != null) {
        if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frameId);
        else cancelAnimationFrame(frameId);
      }
    };
  }, [source, mediaStream, videoRef, pixelTrailRef, annotationStore]);

  useEffect(() => {
    const video = videoRef.current;
    if (video && canvasRef.current) {
      drawVideoOverlay(canvasRef.current, video, annotationStore?.current ?? annotations,
        presentedTimeRef.current ?? video.currentTime, lineCallRef.current,touchesRef.current,Boolean(streamCallback.current),pixelTrailRef?.current);
    }
  }, [annotations, lineCalls, touchEvents, videoRef]);

  return (
    <>
      <video ref={videoRef} src={mediaStream ? undefined : source || undefined} controls={controls && !analysisPending} muted playsInline preload="metadata" onPlay={event=>{if(analysisPending)event.currentTarget.pause();else onVideoPlay?.(event);}} onPause={onVideoPause} onEnded={onVideoEnded} onSeeking={onVideoSeek} />
      <canvas className="video-overlay" ref={canvasRef} aria-label={onCourtPoint ? "Chọn điểm bóng chạm sàn" : "Nhận diện người và quỹ đạo"}
        style={onCourtPoint ? {pointerEvents:'auto',cursor:'crosshair',clipPath:'inset(0 0 40px 0)'} : undefined}
        onPointerDown={onCourtPoint ? (event) => {
          const video=videoRef.current,rect=event.currentTarget.getBoundingClientRect();
          if(video.seeking || !video.videoWidth)return;
          video.pause();
          const fit=Math.min(rect.width/video.videoWidth,rect.height/video.videoHeight);
          const x=(event.clientX-rect.left-(rect.width-video.videoWidth*fit)/2)/fit;
          const y=(event.clientY-rect.top-(rect.height-video.videoHeight*fit)/2)/fit;
          if(x>=0 && y>=0 && x<video.videoWidth && y<video.videoHeight) onCourtPoint([x,y],presentedTimeRef.current ?? video.currentTime);
        } : undefined} />
    </>
  );
}


function App() {
  const [clientId]=useState(analysisClientId);
  const [file, setFile] = useState(null);
  const camera = "side";
  const [mode, setMode] = useState("doubles");
  const [jobId, setJobId] = useState(null);
  const [cameraStream,setCameraStream]=useState(null);
  const [sessionVersion,setSessionVersion]=useState(0);
  // File uploads are decoded sequentially; only actual cameras use frame streaming.
  const [offlineAnalysis,setOfflineAnalysis]=useState(false);
  const useFrameStream=Boolean(cameraStream);
  const useBuffered=Boolean(file && !cameraStream && !offlineAnalysis);
  const playbackController=useRef(null);
  const [playback,setPlayback]=useState({ahead:0,required:10,canStart:false,started:false,waiting:true,wantsPlay:true,rate:1});
  const streamClient=useRef(null);
  const pixelTrail=useRef(null);
  const liveAnnotationStore=useRef([]);
  const committedEvents=useRef([]);
  const eventArrivals=useRef(new Map());
  const [job, setJob] = useState(null);
  const [liveAnnotations, setLiveAnnotations] = useState([]);
  const [liveEvents,setLiveEvents]=useState([]);
  const [mediaTime,setMediaTime]=useState(0);
  const clockThrottle=useRef(0);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const [apiOnline, setApiOnline] = useState(null);
  const [preview,setPreview]=useState(null);
  const previewUrl=preview?.file===file ? preview?.url || "" : "";
  const [reviewRequest,setReviewRequest]=useState(null);
  const mainVideoRef = useRef(null);
  const snapshot=job?.snapshot || (job?.transport==='batch' && liveAnnotations.length ? {
    camera:job.effective_camera || camera,mode,meta:job.live_meta || {fps:job.source_fps || 30,calibrated:false},
    summary:{...job.live_summary,duration_seconds:mainVideoRef.current?.duration || job.processed_seconds || 0,players:job.live_summary?.players || []},
    heatmap:[],heatmap_space:'unavailable',
  } : null);
  const snapshotPlayers=snapshot?.summary?.players || [];
  const result=job?.state==='completed' ? job.result : snapshot ? {...snapshot,video_name:file?.name || 'Camera trực tiếp',
    events:liveEvents,annotations:liveAnnotations,summary:{...snapshot.summary,players:snapshotPlayers,
    duration_seconds:Number.isFinite(mainVideoRef.current?.duration) ? mainVideoRef.current.duration : mediaTime}} : null;

  useEffect(() => {
    if (!file) {
      setPreview(null);
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreview({file,url});
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [file]);

  useEffect(() => {
    let active = true;
    const check=()=>getHealth()
      .then(() => active && setApiOnline(true))
      .catch(() => active && setApiOnline(false));
    check();
    const timer=setInterval(check,2000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  useEffect(()=>()=>{cameraStream?.getTracks().forEach(track=>track.stop());},[cameraStream]);

  useEffect(()=>{
    if(!useFrameStream || (!cameraStream && !previewUrl))return undefined;
    let active=true;
    clockThrottle.current=0;pixelTrail.current?.reset();liveAnnotationStore.current=[];
    committedEvents.current=[];eventArrivals.current=new Map();setLiveAnnotations([]);setLiveEvents([]);setMediaTime(0);setReviewRequest(null);setJobId(null);
    setJob({transport:'frames',state:'ready',mode});
    let uiTimer=null,lastUI=0,pendingJob={},pendingEvents=[];
    const flushUI=()=>{uiTimer=null;lastUI=performance.now();if(!active)return;setLiveAnnotations(liveAnnotationStore.current);setLiveEvents(pendingEvents);setJob(previous=>({...previous,...pendingJob}));};
    const client=new FrameStreamClient({url:frameSocketUrl(API_BASE),camera,mode,source:cameraStream ? 'camera' : 'file',maxInFlight:1,latestOnly:true,ballObservations:t=>pixelTrail.current?.observations(t) || [],
      onStatus:status=>{if(!active)return;if(status.state==='error')setError(status.message);
        if(status.id)setJobId(status.id);
        setJob(previous=>({...previous,transport:'frames',connection:status.state}));
        if(status.state==='ready' && file && !cameraStream && mainVideoRef.current?.currentTime===0){
          mainVideoRef.current.play().catch(()=>{});
        }},
      onResult:data=>{
        if(!active || !data.annotation)return;
        if(data.lane!=='scene')pixelTrail.current?.seed(data.annotation);
        const stamp=events=>stampEventArrivals(events,eventArrivals.current,mainVideoRef.current?.currentTime ?? data.source_time,data.epoch);
        if(data.events_delta!==undefined || data.provisional_events!==undefined){
          const merged=mergeStreamEvents(committedEvents.current,stamp(data.events_delta || []),stamp(data.provisional_events || []));
          committedEvents.current=merged.committed;pendingEvents=merged.events;
        }
        const patch={...data.annotation,epoch:data.epoch};
        if(data.lane==='scene' || data.lane==='ball')patch.court_split_lane=true;
        if(data.lane==='scene'){
          patch.court_scene_sample=true;
          patch.court_scene_view=patch.primary_view;
          patch.court_scene_corners=patch.court_corners;
          patch.court_scene_reset=patch.court_reset===true;
          patch.court_display_received_time=mainVideoRef.current?.currentTime ?? patch.time;
        }
        liveAnnotationStore.current=upsertAnnotation(liveAnnotationStore.current,patch);
        pendingJob={...pendingJob,transport:'frames',state:mainVideoRef.current?.ended ? 'ended' : mainVideoRef.current?.paused ? 'paused' : 'watching'};
        if(data.snapshot)pendingJob.snapshot=data.snapshot;
        for(const key of ['effective_camera','near_court_status','source_fps','frame_processing_ms','coverage_limited','source_time','client_skipped_frames','ball_diagnostics'])if(data[key]!==undefined)pendingJob[key]=data[key];
        if(data.lane!=='scene'){
          pendingJob.analysis_fps=data.received_fps || 1000/Math.max(1,data.frame_processing_ms);
          pendingJob.latency_ms=data.round_trip_ms;
        }
        if(data.events_delta?.length || data.provisional_events?.length || performance.now()-lastUI>=100){clearTimeout(uiTimer);flushUI();}
        else if(uiTimer===null)uiTimer=setTimeout(flushUI,100-(performance.now()-lastUI));
      }});
    streamClient.current=client;
    if(file && !cameraStream){client.connect();mainVideoRef.current?.play().catch(()=>{});}
    return ()=>{active=false;clearTimeout(uiTimer);client.close();if(streamClient.current===client)streamClient.current=null;};
  },[previewUrl,cameraStream,camera,mode,sessionVersion,useFrameStream,file]);

  useEffect(()=>{
    if(!file || cameraStream)return;
    let active=true,timer,annotationsSince=0,eventsSince=0,committed=[],remoteJobId=null,terminal=false;
    const sequence=nextAnalysisSequence();
    const controller=new AbortController();
    setLiveAnnotations([]);setLiveEvents([]);setMediaTime(0);setReviewRequest(null);setJobId(null);
    setJob({transport:'batch',buffered:useBuffered,state:'uploading',progress:0,ready_through:0,stage:'Đang tải video lên',mode});
    const poll=async id=>{
      try {
        const next=await getAnalysis(id,annotationsSince,eventsSince,controller.signal);
        if(!active)return;
        terminal=['completed','failed','cancelled'].includes(next.state);
        annotationsSince=next.annotations_total ?? annotationsSince;
        eventsSince=next.events_total ?? eventsSince;
        if(next.annotations_delta?.length)setLiveAnnotations(items=>[...items,...next.annotations_delta]);
        const merged=mergeStreamEvents(committed,next.events_delta || [],next.live_line_calls || []);
        committed=merged.committed;setLiveEvents(merged.events);
        setJob({...next,transport:'batch'});
        if(['queued','processing','cancelling'].includes(next.state))timer=setTimeout(()=>poll(id),useBuffered?300:400);
      } catch(e){if(active && e.name!=='AbortError'){setError(e.message);setJob(previous=>({...previous,state:'failed'}));}}
    };
    // Let an in-flight upload return its ID, even if the selection changes,
    // so it can be cancelled rather than becoming an orphan on the server.
    startAnalysis(file,camera,mode,undefined,clientId,sequence,useBuffered).then(created=>{
      remoteJobId=created.id;
      if(!active){cancelAnalysis(created.id).catch(()=>{});return;}
      setJobId(created.id);poll(created.id);
    }).catch(e=>{if(active && e.name!=='AbortError'){setError(e.message);setJob(previous=>({...previous,state:'failed'}));}});
    return ()=>{
      active=false;clearTimeout(timer);controller.abort();
      if(remoteJobId && !terminal)cancelAnalysis(remoteJobId).catch(()=>{});
    };
  },[file,cameraStream,camera,mode,sessionVersion,clientId,offlineAnalysis,useBuffered]);

  useEffect(()=>{
    const video=mainVideoRef.current;
    if(!useBuffered || !previewUrl || !video)return;
    video.pause();video.playbackRate=1;
    setPlayback({ahead:0,required:10,canStart:false,started:false,waiting:true,wantsPlay:true,rate:1});
    const control=new ProgressivePlayback(video,next=>setPlayback(previous=>(
      previous.canStart===next.canStart && previous.started===next.started &&
      previous.waiting===next.waiting && previous.wantsPlay===next.wantsPlay &&
      previous.blocked===next.blocked && previous.failed===next.failed &&
      previous.completed===next.completed && previous.rate===next.rate &&
      Math.abs(previous.ahead-next.ahead)<.2 && previous.required===next.required ? previous : next
    )),{initialBuffer:6,resumeBuffer:2,autoPlay:true,adaptive:true,minRate:.25,maxRate:1});
    playbackController.current=control;
    return ()=>{control.destroy();if(playbackController.current===control)playbackController.current=null;video.pause();};
  },[useBuffered,previewUrl,sessionVersion,mode]);

  useEffect(()=>{
    const control=playbackController.current;if(!control || !useBuffered || (job?.mode && job.mode!==mode))return;
    if(job?.id && job.id!==jobId)return;
    if(job?.state==='failed' || job?.state==='cancelled'){control.fail();return;}
    // A ready watermark and its annotations are published in the same response.
    const last=liveAnnotations.at(-1)?.time ?? 0;
    const ready=job?.state==='completed' ? job.ready_through : Math.min(job?.ready_through || 0,last);
    control.update(ready,job?.state==='completed');
  },[job,jobId,liveAnnotations,useBuffered,previewUrl,sessionVersion,mode]);

  function exportResult() {
    if (!result) return;
    if(result.meta?.binary_upload){
      // This is an explicit user-requested JSON export only.
      const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:"application/json"}));
      const anchor=document.createElement("a");anchor.href=url;anchor.download="result.json";anchor.click();
      window.setTimeout(()=>URL.revokeObjectURL(url),1000);return;
    }
    const calls=new Map();
    for(const e of result.events || []) {
      if(e.type!=='bounce' || !['confirmed','estimated'].includes(e.ground_contact) || !e.verdict)continue;
      const anchor=e.ground_frame ?? e.frame;
      for(let f=anchor;f<anchor+Math.max(2,Math.round(result.meta.fps*.4));f++)calls.set(f,{verdict:e.verdict,estimated:!!e.needs_review || e.line_call_confidence==='estimated',ground_confirmed:e.ground_contact==='confirmed',ground_estimated:e.ground_contact==='estimated' || !!e.fault,frame:anchor,t:e.ground_time ?? e.t});
    }
    const exported={...result,annotations:result.annotations.map(a=>({...a,line_call:calls.get(a.frame) || null}))};
    const url = URL.createObjectURL(new Blob([JSON.stringify(exported, null, 2)], {type: "application/json"}));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "result.json";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function chooseFile(nextFile) {
    mainVideoRef.current?.pause();streamClient.current?.close();
    setReviewRequest(null);
    setOfflineAnalysis(false);
    if (!nextFile) {
      setFile(null);
      setJob(null);
      setJobId(null);
      setLiveAnnotations([]);setLiveEvents([]);setMediaTime(0);
      setError("");
      return;
    }
    setFile(nextFile);
    setJob(null);
    setJobId(null);
    setLiveAnnotations([]);setLiveEvents([]);setMediaTime(0);
    setError("");
  }

  function handleFileInputChange(event) {
    const nextFile=event.currentTarget.files?.[0];event.currentTarget.value='';
    chooseSource(nextFile);
  }
  function chooseSource(nextFile) {
    if(!nextFile)return;
    mainVideoRef.current?.pause();streamClient.current?.close();
    cameraStream?.getTracks().forEach(track=>track.stop());setCameraStream(null);chooseFile(nextFile);
  }
  async function openCamera() {
    setError('');
    try {
      if(!navigator.mediaDevices?.getUserMedia)throw new Error('Camera cần HTTPS hoặc localhost trong trình duyệt.');
      const stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1920},height:{ideal:1080},frameRate:{ideal:30}},audio:false});
      mainVideoRef.current?.pause();streamClient.current?.close();chooseFile(null);setCameraStream(stream);
    } catch(error){setError(error.message);}
  }
  function startNewSession(offline=false) {
    const video=mainVideoRef.current;
    video?.pause();streamClient.current?.close();
    if(file && video && video.readyState>=1)video.currentTime=0;
    setJob(null);setJobId(null);setError('');setOfflineAnalysis(offline===true);setSessionVersion(v=>v+1);
  }


  function openLandingReview(time) {
    setReviewRequest({time,id:Date.now()});
  }

  const nearCourtStatus = result?.meta?.near_court_status ?? job?.near_court_status;
  const binaryUpload=!!(result?.meta?.binary_upload || job?.binary_upload);
  const bufferedInProgress=useBuffered && job?.state!=='completed';
  const baseLandingCalls=binaryUpload && !bufferedInProgress ? resultLandingCalls(result) : (result?.events?.filter(event=>(event.type==='bounce' && ['confirmed','estimated'].includes(event.ground_contact)) && event.verdict) ?? liveEvents.filter(e=>e.type==='bounce' && e.verdict) ?? []);
  const allLandingCalls=[...baseLandingCalls,...(binaryUpload && !useBuffered && !result?.meta?.verified_buffered_calls ? result?.trajectory_exits || [] : [])].filter(isBinaryLandingCall).sort((a,b)=>a.t-b.t);
  const videoLandingCalls=(job?.transport==='frames' ? mergeLandingDisplays(allLandingCalls,liveLandingDisplays(liveEvents,eventArrivals.current,mediaTime,streamClient.current?.epoch)) : allLandingCalls).filter(isBinaryLandingCall);
  const nearCalls=[...videoLandingCalls].filter(e=>(e.ground_time ?? e.t)<=mediaTime+.005).reverse();
  const effectiveCamera=result?.camera || job?.effective_camera;
  const isProcessing=job?.transport==='batch' && ['uploading','queued','processing'].includes(job?.state);
  const isWatching=job?.state==='watching' || isProcessing;

  return (
    <main className="page-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Pickleball Analyzer">
          <span className="brand-mark">P</span>
          <span>pickleball<span className="brand-muted">.lab</span></span>
        </a>
        <div className="topbar-right">
          <span className={`service-state ${apiOnline ? "online" : apiOnline === false ? "offline" : ""}`}>
            <i /> {apiOnline ? "Máy chủ sẵn sàng" : apiOnline === false ? "Chưa kết nối máy chủ" : "Đang kết nối"}
          </span>
          <span className="topbar-separator" />
          <span className="local-badge">PHÂN TÍCH VIDEO</span>
        </div>
      </header>

      <section className="intro">
        <div>
          <div className="eyebrow"><span>•</span> COURTSIDE ANALYTICS</div>
          <h1>Nhận diện sân và bóng chạm đất</h1>
          <p>Chọn video để phát liên tục và phân tích sân, bóng chạm đất trực tiếp.</p>
        </div>
        <div className="privacy-note"><span className="privacy-icon">⌂</span><span>Video được xử lý<br /><b>trên máy chủ của bạn</b></span></div>
      </section>

      <section className="upload-toolbar">
        <label className="camera-select">
          <span>Camera phân tích</span>
          <select value={camera} disabled><option value="side">Góc thường · Side</option></select>
        </label>
        {(file || cameraStream) && <button type="button" className="text-button" disabled={isProcessing} onClick={()=>startNewSession()}>{cameraStream ? 'Bắt đầu phiên mới' : 'Phân tích lại'}</button>}
        <div className="mode-selector" role="group" aria-label="Chế độ thi đấu">
          <span>Chế độ</span>
          <button type="button" className={mode === "singles" ? "selected" : ""} onClick={() => setMode("singles")} disabled={isWatching}>Đơn</button>
          <button type="button" className={mode === "doubles" ? "selected" : ""} onClick={() => setMode("doubles")} disabled={isWatching}>Đôi</button>
        </div>
        <div className="toolbar-note">{cameraStream ? 'Camera live · ưu tiên khung hiện tại.' : offlineAnalysis ? 'Phân tích chi tiết toàn video.' : 'VAR · tự phát phần đã phân tích, AI tiếp tục xử lý phần sau.'}</div>
      </section>

      {error && <div className="error-banner" role="alert">{error}</div>}
      {apiOnline === false && (
        <div className="warning-banner">
          Chưa kết nối backend. Khởi động API tại <code>http://127.0.0.1:8000</code> rồi tải lại trang.
        </div>
      )}

      <section className="analysis-grid">
        <div className="left-column">
          <article className="panel video-panel">
            <div className="panel-heading">
              <div><h2>Video trận đấu</h2><p>{file ? file.name : cameraStream ? "Camera trực tiếp" : "Chọn video rồi bấm phát"}</p></div>
              {(file || cameraStream) && <span className="complete-tag"><i /> {cameraStream ? 'CAMERA TRỰC TIẾP' : job?.state==='completed' ? 'ĐÃ PHÂN TÍCH' : job?.state==='ended' ? 'ĐÃ PHÁT XONG' : 'ĐANG PHÂN TÍCH'}</span>}
            </div>
            {file || cameraStream ? (
              <div className="video-frame">
                <VideoWithOverlay
                  key={`main:${previewUrl}:${sessionVersion}:${mode}`}
                  source={previewUrl}
                  mediaRef={mainVideoRef}
                  pixelTrailRef={useFrameStream ? pixelTrail : undefined}
                  annotationStore={useFrameStream ? liveAnnotationStore : undefined}
                  analysisPending={!!file && offlineAnalysis && job?.state!=='completed' && job?.state!=='failed'}
                  controls={true}
                  annotations={job?.state==='completed' ? result?.annotations || [] : useFrameStream || useBuffered ? liveAnnotations : []}
                  lineCalls={useFrameStream || useBuffered || job?.state==='completed' ? videoLandingCalls : []}
                  touchEvents={result?.contact_markers || []}
                  mediaStream={cameraStream}
                  onVideoFrame={useFrameStream ? (video,metadata)=>streamClient.current?.submit(video,metadata) : undefined}
                  onVideoPlay={useFrameStream ? ()=>{streamClient.current?.connect();setJob(previous=>({...previous,state:'watching'}));} : undefined}
                  onVideoPause={useFrameStream ? event=>{const state=event.currentTarget.ended ? 'ended' : 'paused';setJob(previous=>previous ? {...previous,state} : previous);} : undefined}
                  onVideoEnded={useFrameStream ? ()=>setJob(previous=>previous ? {...previous,state:'ended'} : previous) : undefined}
                  onVideoSeek={()=>{streamClient.current?.seek();pixelTrail.current?.reset();if(useFrameStream){liveAnnotationStore.current=[];setLiveAnnotations([]);}}}
                  onMediaTime={t=>{if(useBuffered)playbackController.current?.tick();if(Math.abs(t-clockThrottle.current)>.20){clockThrottle.current=t;setMediaTime(t);}}}

                />
                <div className="processing-chip"><span className={isProcessing || job?.state==='watching' ? 'spinner' : ''} />
                  {!useFrameStream ? (job?.state==='completed' ? 'Đã phân tích · 100%' : job?.state==='failed' ? 'Phân tích thất bại' : useBuffered && playback.blocked ? 'Bấm Phát VAR để bắt đầu' : useBuffered && playback.waiting ? (playback.started ? 'Đang đệm tiếp · tự phát khi đủ' : 'Đang chuẩn bị đoạn đầu')  : `${job?.stage || 'Đang chuẩn bị'} · ${job?.progress || 0}%`) : job?.connection==='error' ? 'AI mất kết nối · video vẫn phát' : job?.connection==='connecting' ? 'Đang kết nối AI…' : job?.state==='ended' ? 'Đã phát hết video' : job?.state==='watching' ? 'Nhận diện khung đang phát' : 'Bấm phát để nhận diện'}
                </div>
              </div>
            ) : (
              <label
                className={`dropzone ${dragging ? "dragging" : ""}`}
                onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={(event) => {
                  event.preventDefault();
                  setDragging(false);
                  chooseSource(event.dataTransfer.files?.[0]);
                }}
              >
                <input type="file" accept="video/*,.mkv,.mts" onChange={handleFileInputChange} />
                <span className="upload-icon">↑</span>
                <strong>Kéo thả video vào đây</strong>
                <span>hoặc <em>chọn video từ thiết bị</em></span>
                <small>MP4, MOV, AVI, MKV, WEBM</small>
              </label>
            )}
            {useFrameStream && job?.analysis_fps>0 && <div className="progress-label"><span>AI {job.analysis_fps.toFixed(1)} / {job.source_fps || 0} FPS · {Math.round(job.latency_ms || 0)} ms</span><span>{job.client_skipped_frames || 0} frame không gửi{job.coverage_limited ? ' · độ phủ hạn chế' : ''}</span></div>}
            {useFrameStream && job?.ball_diagnostics && <p className="near-court-status">Bóng: {job.ball_diagnostics.measured_frames}/{job.ball_diagnostics.received_frames} frame bám được · YOLO có ứng viên: {job.ball_diagnostics.candidate_frames} · Chưa thấy sân: {job.ball_diagnostics.court_rejected_frames} · ROI: {job.ball_diagnostics.roi_passes || 0} · Quét toàn cảnh: {job.ball_diagnostics.global_passes || 0} · Tìm lại: {job.ball_diagnostics.search_passes || 0}{job.ball_diagnostics.static_camera_hold ? ' · Sân ổn định' : ''}</p>}
            {useBuffered && <div className="video-actions">
              <button type="button" className="text-button" disabled={job?.state==='failed' || job?.state==='cancelled'} onClick={()=>{
                if(playback.wantsPlay)playbackController.current?.requestPause();
                else playbackController.current?.requestPlay();
              }}>{playback.wantsPlay ? (playback.waiting?'Tạm dừng tự phát':'Tạm dừng VAR') : 'Phát VAR'}</button>
              <label>Tốc độ phát <select aria-label="Tốc độ phát VAR" value={playback.rate ?? 1} onChange={event=>{
                if(mainVideoRef.current)mainVideoRef.current.playbackRate=Number(event.target.value);
              }}><option value={1}>1×</option><option value={.75}>0,75×</option><option value={.5}>0,5×</option><option value={.25}>0,25×</option></select></label>
              <span>{job?.state==='completed' ? 'Toàn bộ video đã sẵn sàng' : playback.blocked ? 'Trình duyệt chặn tự phát · bấm Phát VAR' : playback.waiting
                ? `Đang đệm ${playback.ahead.toFixed(1)} / ${playback.required.toFixed(1)} giây · tự phát khi đủ`
                : playback.wantsPlay && playback.started ? 'Đang phát phần đã xử lý · AI xử lý tiếp ở nền' : 'Đã tạm dừng · AI vẫn xử lý video'}</span>
            </div>}
            {useBuffered && job?.analysis_fps>0 && <div className="progress-label"><span>AI {job.analysis_fps.toFixed(1)} / {Number(job.source_fps || 0).toFixed(1)} FPS · đệm {Math.max(0,(job.ready_through || 0)-mediaTime).toFixed(1)}s</span><span>{job.ready_frames || 0}/{job.processed_frames || 0} frame sẵn sàng · {job.buffered_measured_frames || 0} điểm bóng đo</span></div>}
            {useBuffered && job?.state==='processing' && job?.analysis_fps>0 && job.analysis_fps<job.source_fps*(playback.rate ?? 1) && <p className="near-court-status">AI đang xử lý chậm hơn tốc độ phát. Có thể chọn tốc độ phát thấp hơn để giảm thời gian đệm; video sẽ tự tạm dừng nếu bắt kịp AI.</p>}
            {useBuffered && job?.bounce_recovery && <p className="near-court-status">Cứu bóng: {job.bounce_recovery.recovered_frames || 0}/{job.bounce_recovery.inference_frames || 0} frame dò lại · {job.bounce_recovery.ambiguous_frames || 0} frame còn nhiễu</p>}
            {useBuffered && job?.bounce_rejections && Object.keys(job.bounce_rejections).length>0 && <p className="near-court-status">Ứng viên nảy chưa được công bố: {Object.entries(job.bounce_rejections).map(([k,v])=>`${k}: ${v}`).join(' · ')}</p>}
            {useBuffered && job?.court_checks && <p className="near-court-status">Sân: {job.court_checks.court_local_checks || 0} lần kiểm tra vạch nhanh · {job.court_checks.court_full_checks || 0} lần quét toàn sân</p>}
            {useBuffered && job?.stage_ms && <p className="near-court-status">Trung bình mỗi frame: {Object.entries(job.stage_ms).map(([k,v])=>({decode:'đọc',court:'sân',ball:'bóng',players:'người',events:'sự kiện',paint:'vạch sơn',other:'khác'}[k] || k)+': '+v.toFixed(1)+' ms').join(' · ')}</p>}
            {file && job?.transport==='batch' && <div className="progress-area">
              <div className="progress-label"><span>{job.stage || 'Đang chuẩn bị phân tích'}</span><b>{job.progress || 0}%</b></div>
              <div className="progress-track" role="progressbar" aria-label="Tiến độ phân tích video" aria-valuemin={0} aria-valuemax={100} aria-valuenow={job.progress || 0}><span style={{width:`${job.progress || 0}%`}} /></div>
            </div>}
            {file && previewUrl && (useFrameStream || job?.state==='completed') && <ReplayPanel key={`${previewUrl}:${sessionVersion}`} source={previewUrl} mainVideoRef={mainVideoRef} annotations={result?.annotations || liveAnnotations} lineCalls={allLandingCalls} touchEvents={result?.contact_markers || []} reviewRequest={reviewRequest} Player={VideoWithOverlay} />}
            {file && <div className="video-actions"><button type="button" className="text-button" onClick={() => chooseFile(null)}>Đóng phiên · Xóa các đoạn VAR</button></div>}
            {file && (
              <div className="video-actions">
                {result && <button type="button" className="text-button" onClick={exportResult}>Tải kết quả JSON</button>}
                {useBuffered && <button type="button" className="text-button" onClick={()=>startNewSession(true)}>Kiểm tra chi tiết toàn video</button>}
                <label className="text-button file-replace">
                  Chọn video khác
                  <input type="file" accept="video/*,.mkv,.mts" onChange={handleFileInputChange} />
                </label>
                {(job?.state === "failed" || error) && (
                  <button type="button" className="text-button" onClick={()=>startNewSession()}>Phân tích lại</button>
                )}
                <span>{file.name} · {(file.size / (1024 * 1024)).toFixed(1)} MB</span>
              </div>
            )}
            {job?.state === "failed" && <div className="analysis-error">Phân tích thất bại: {job.error}</div>}
          </article>

        </div>

        <aside className="right-column">
          <article className="panel stats-panel">
            <div className="panel-heading compact-heading">
              <div><h2>Tổng quan video</h2><p>{result?.video_name || "Thống kê video"}</p></div>
              {effectiveCamera && <span className="camera-tag">{effectiveCamera.toUpperCase()}</span>}
            </div>
            <div className="metric-grid">
              {job?.state==='completed' && result?.meta?.contact_observations && <div className="metric-card wide-metric"><b>{result.meta.contact_observations.final_measured_frames ?? 0} / {result.meta.n_frames_processed}</b><span>Frame có bóng đo được sau tracking</span></div>}
              <div className="metric-card wide-metric"><span className="metric-icon teal">↗</span><b>{nearCalls.length}</b><span>Kết quả IN/OUT</span></div>
              <div className="metric-card wide-metric"><span className="metric-icon amber">◷</span><b>{result ? formatTime(result.summary.duration_seconds) : job?.processed_seconds ? formatTime(job.processed_seconds) : "-"}</b><span>{cameraStream ? 'Đã quay' : result ? 'Thời lượng video' : 'Vị trí đang xem'}</span></div>
            </div>
            {(result?.meta?.camera_selection || job?.camera_selection)?.corrected && <p className="unassigned-note">Đã tự điều chỉnh góc quay theo hình sân: {(result?.meta?.camera_selection || job.camera_selection).requested.toUpperCase()} → {effectiveCamera?.toUpperCase()}.</p>}
          </article>

          <article className="panel near-court-panel">
            <div className="panel-heading compact-heading">
              <div><h2>Bóng chạm sàn · IN/OUT tự động</h2><p>Nhận diện điểm nảy và đối chiếu đường biên sân</p></div>
              <span className="map-badge">{binaryUpload ? 'TOÀN SÂN · ƯỚC LƯỢNG' : (nearCourtStatus?.scope || (effectiveCamera==='top' ? 'full' : 'near'))==='full' ? 'TOÀN SÂN' : 'NỬA SÂN GẦN'}</span>
            </div>
            <p className="near-court-status">{nearCourtStatus?.message || "Kết quả xuất hiện từ các khung đang phát."}</p>
            {!binaryUpload && effectiveCamera==='side' && nearCourtStatus?.scope!=='full' && <p className="near-court-status">Vùng xét: từ lưới đến đường cuối sân gần camera, gồm kitchen.</p>}
            {nearCalls.length ? <div className="near-call-list">{nearCalls.map((event,index) => (
              <button type="button" className="near-call-event" key={`${event.frame}-${index}`} onClick={()=>openLandingReview(event.ground_time ?? event.t)}>
                <strong className={`call-verdict call-${event.verdict.toLowerCase()}`}>{landingCallLabel(event)}</strong>
                <span>{landingReason(event.rule_reason)}{binaryUpload ? (event.contact_method==='bracketed_bbox_fitted_bottom' ? ' · Fit quỹ đạo' : ' · Ước lượng') : ''}<small> · VAR 0.25×</small></span>
                <time>{formatTime(event.ground_time ?? event.t)}</time>
              </button>
            ))}</div> : <p className="near-court-empty">Chưa phát hiện điểm nảy có đủ quỹ đạo và hình sân để đưa ra IN/OUT.</p>}
            <p className="near-court-status">1 = IN, 2 = OUT. Điểm chạm trong sân hoặc chạm biên tính IN; ngoài đường biên tính OUT.</p>
            {binaryUpload && job?.state==='completed' && result?.meta?.landing_diagnostics && <p className="near-court-status">Ứng viên nảy: {result.meta.landing_diagnostics.retained} · Tạm hoãn: {result.meta.landing_diagnostics.deferred} · Có điểm chạm ước lượng: {result.meta.landing_diagnostics.measured_contact + (result.meta.landing_diagnostics.fitted_contact ?? 0)} · Có IN/OUT: {result.meta.landing_diagnostics.published} · OUT suy đoán: {result.meta.trajectory_exit_count ?? 0}</p>}
          </article>


          <article className="panel court-panel">
            <div className="panel-heading compact-heading">
              <div><h2>Bản đồ di chuyển</h2><p>{result?.heatmap_space === "normalized_court" ? "Vị trí tương đối theo vùng sân nhận diện" : "Vị trí người chơi trên toàn sân"}</p></div>
              <span className="map-badge">{result?.heatmap_space === "normalized_court" ? "ƯỚC LƯỢNG" : "HEATMAP"}</span>
            </div>
            {result?.heatmap?.length ? (
              <>
                <MemoCourtHeatmap data={result.heatmap} mode={mode} relative={result.heatmap_space === "normalized_court"} />
                {result.heatmap_space === "normalized_court" && <p className="relative-heatmap-note">Bản đồ vị trí tương đối từ vùng sân được nhận diện.</p>}
              </>
            ) : result ? (
              <div className="calibration-message">
                <span className="calibration-icon">□</span>
                <strong>Chưa đủ dữ liệu vị trí trên sân</strong>
                <span>Cần nhận diện được vùng sân và người chơi để tạo bản đồ di chuyển. Bản đồ cập nhật từ các khung được quan sát trong phiên này.</span>
              </div>
            ) : <EmptyCourt />}
          </article>
        </aside>
      </section>

      <section className="touch-analysis-note">
        <div className="analysis-note">
          <span>ⓘ</span>
          <p><b>Lưu ý về kết quả</b><br />Hệ thống tập trung nhận diện sân và bóng chạm đất. Điểm chạm ước tính cần được kiểm tra lại; không nhận diện cú đánh hoặc tính điểm trận đấu.</p>
        </div>
      </section>
      <footer className="footer"><span>pickleball.lab</span><span>Phân tích video hỗ trợ · Kết quả AI cần được kiểm tra lại</span></footer>
    </main>
  );
}

export default App;
