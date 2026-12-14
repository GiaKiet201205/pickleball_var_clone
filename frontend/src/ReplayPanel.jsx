import { useEffect, useRef, useState } from "react";
import { appendReplay, crossedMilestone, MAX_REPLAYS, replayRange } from "./replay.mjs";
import { markerRange, MAX_MARKERS } from "./review.mjs";
import ReviewViewer from "./ReviewViewer.jsx";
import { annotationAt } from "./overlay.mjs";

const DECISIONS = ["Chưa xem", "IN", "OUT", "Lỗi Kitchen", "Lỗi khác", "Chưa đủ bằng chứng"];
const EMPTY_DRAWINGS = [];

function time(seconds) {
  const value = Math.max(0, Math.floor(seconds || 0));
  return `${String(Math.floor(value / 60)).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`;
}

export default function ReplayPanel({ source, mainVideoRef, annotations, Player, lineCalls=null, touchEvents=[], reviewRequest=null }) {
  const [clips, setClips] = useState([]);
  const [selected, setSelected] = useState(null);
  const [speed, setSpeed] = useState(0.5);
  const [loop, setLoop] = useState(true);
  const [position, setPosition] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [started, setStarted] = useState(false);
  const [hasTime, setHasTime] = useState(false);
  const [markers, setMarkers] = useState([]);
  const [activeMarker, setActiveMarker] = useState(null);
  const [fullscreenError, setFullscreenError] = useState("");
  const panelRef = useRef(null);
  const replayRef = useRef(null);
  const seekTarget = useRef(null);
  const markerId = useRef(0);
  const manualId = useRef(0);
  const seenMilestones = useRef(new Set());
  const clip = clips.find((item) => item.id === selected);
  const marker = markers.find((item) => item.id === activeMarker);
  const fps = annotationAt(annotations, position)?.fps || annotations[0]?.fps || 30;

  useEffect(() => {
    if (!reviewRequest || !Number.isFinite(reviewRequest.time)) return;
    const duration=mainVideoRef.current?.duration;
    const range=markerRange(reviewRequest.time,duration);
    if (!range) return;
    const item={...range,id:`landing-${reviewRequest.id}`,automatic:false};
    setClips(items=>appendReplay(items,item));
    setSpeed(.25);
    openClip(item,Math.max(range.start,reviewRequest.time-.6));
    panelRef.current?.scrollIntoView({block:'center',behavior:'smooth'});
  },[reviewRequest]);

  useEffect(() => {
    const video = mainVideoRef.current;
    if (!video) return undefined;
    let previous = video.currentTime;
    const resetPosition = () => { previous = video.currentTime; };
    const onPlay = () => { resetPosition(); setStarted(true); };
    const onTime = () => {
      const current = video.currentTime;
      setHasTime(current > 0);
      if (!video.seeking && (!video.paused || video.ended)) {
        const end = crossedMilestone(previous, current);
        if (end !== null && !seenMilestones.current.has(end)) {
          seenMilestones.current.add(end);
          const range = replayRange(end);
          setClips((items) => appendReplay(items, { ...range, id: `auto-${end}`, automatic: true }));
        }
      }
      previous = current;
    };
    video.addEventListener("play", onPlay);
    video.addEventListener("timeupdate", onTime);
    video.addEventListener("ended", onTime);
    video.addEventListener("seeking", resetPosition);
    video.addEventListener("seeked", resetPosition);
    return () => {
      video.removeEventListener("play", onPlay);
      video.removeEventListener("timeupdate", onTime);
      video.removeEventListener("ended", onTime);
      video.removeEventListener("seeking", resetPosition);
      video.removeEventListener("seeked", resetPosition);
    };
  }, [source, mainVideoRef]);

  useEffect(() => {
    const video = replayRef.current;
    if (!video || !clip) return undefined;
    const initialize = () => {
      video.pause();
      const target = seekTarget.current ?? clip.start;
      video.currentTime = Math.max(clip.start, Math.min(clip.end, target));
      seekTarget.current = null;
      video.playbackRate = speed;
      setPosition(video.currentTime);
      setPlaying(false);
    };
    if (video.readyState >= 1) initialize();
    video.addEventListener("loadedmetadata", initialize);
    return () => video.removeEventListener("loadedmetadata", initialize);
  }, [clip?.id]);

  useEffect(() => {
    const video = replayRef.current;
    if (!video || !clip) return undefined;
    video.playbackRate = speed;
    const boundPlayback = () => {
      if (video.readyState < 1) return;
      if (video.currentTime >= clip.end || video.ended) {
        if (loop && !video.paused) video.currentTime = clip.start;
        else {
          video.pause();
          if (video.currentTime > clip.end) video.currentTime = clip.end;
        }
      } else if (video.currentTime < clip.start) video.currentTime = clip.start;
      setPosition(Math.min(clip.end, Math.max(clip.start, video.currentTime)));
    };
    const onPlay = () => setPlaying(true);
    const onPause = () => setPlaying(false);
    const onEnded = () => {
      if (loop) {
        video.currentTime = clip.start;
        video.play().catch(() => setPlaying(false));
      }
    };
    // Use decoded frames when available so the range ends at the displayed
    // frame rather than waiting for the browser's slower timeupdate event.
    let frame;
    const tick = () => {
      boundPlayback();
      frame = video.requestVideoFrameCallback ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
    };
    tick();
    video.addEventListener("timeupdate", boundPlayback);
    video.addEventListener("play", onPlay);
    video.addEventListener("pause", onPause);
    video.addEventListener("ended", onEnded);
    return () => {
      if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frame);
      else cancelAnimationFrame(frame);
      video.removeEventListener("timeupdate", boundPlayback);
      video.removeEventListener("play", onPlay);
      video.removeEventListener("pause", onPause);
      video.removeEventListener("ended", onEnded);
    };
  }, [clip, speed, loop]);

  function saveNow() {
    const range = replayRange(mainVideoRef.current?.currentTime);
    if (!range) return;
    setClips((items) => appendReplay(items, { ...range, id: `manual-${++manualId.current}`, automatic: false }));
  }

  function openClip(item, target = item.start) {
    mainVideoRef.current?.pause();
    setActiveMarker(null);
    if (selected === item.id) seek(target);
    else seekTarget.current = target;
    setSelected(item.id);
  }

  function openMarker(item) {
    const existing = clips.find((value) => value.start <= item.time &&
      (value.end > item.time || (value.end === item.time && item.time === mainVideoRef.current?.duration)));
    const range = markerRange(item.time, mainVideoRef.current?.duration);
    if (!existing && !range) return;
    const targetClip = existing || { ...range, id: `review-${++manualId.current}`, automatic: false };
    if (!existing) setClips((items) => appendReplay(items, targetClip));
    openClip(targetClip, item.time);
    setActiveMarker(item.id);
  }

  function markCurrent(video) {
    if (!video || !Number.isFinite(video.duration)) return;
    const item = { id: ++markerId.current, time: video.currentTime, label: "Pha bóng", decision: "Chưa xem", note: "" };
    setMarkers((items) => [...items, item].slice(-MAX_MARKERS));
    openMarker(item);
  }

  function updateMarker(values) {
    setMarkers((items) => items.map((item) => item.id === activeMarker ? { ...item, ...values } : item));
  }

  async function toggleFullscreen() {
    setFullscreenError("");
    try {
      if (document.fullscreenElement === panelRef.current) await document.exitFullscreen();
      else if (panelRef.current?.requestFullscreen) await panelRef.current.requestFullscreen();
      else setFullscreenError("Trình duyệt này chưa hỗ trợ toàn màn hình cho bảng VAR.");
    } catch {
      setFullscreenError("Chưa mở được toàn màn hình. Bạn có thể dùng chế độ toàn màn hình của trình duyệt.");
    }
  }

  function seek(value) {
    const video = replayRef.current;
    if (!video || !clip) return;
    video.pause();
    video.currentTime = Math.max(clip.start, Math.min(clip.end, value));
    setPosition(video.currentTime);
  }

  function step(direction) {
    seek((replayRef.current?.currentTime ?? position) + direction / fps);
  }

  function togglePlayback() {
    const video = replayRef.current;
    if (!video) return;
    if (!video.paused) video.pause();
    else {
      if (video.currentTime >= clip.end - 0.01) video.currentTime = clip.start;
      video.play().catch(() => setPlaying(false));
    }
  }

  return (
    <section ref={panelRef} className="replay-panel" tabIndex={0} aria-label="Xem lại VAR trong phiên" onKeyDown={(event) => {
      if (!clip || event.altKey || event.ctrlKey || event.metaKey || event.target.closest("input, textarea, select, button") || event.repeat) return;
      if (event.key === " ") { event.preventDefault(); togglePlayback(); }
      if (event.key === "ArrowLeft") { event.preventDefault(); step(-1); }
      if (event.key === "ArrowRight") { event.preventDefault(); step(1); }
      if (event.key.toLowerCase() === "m") { event.preventDefault(); markCurrent(replayRef.current); }
    }}>
      <div className="replay-heading"><strong>Xem lại VAR</strong><span>CHỈ TRONG PHIÊN NÀY</span><button type="button" onClick={toggleFullscreen}>Bật / tắt toàn màn hình</button></div>
      {fullscreenError && <p role="status">{fullscreenError}</p>}
      <p>Mỗi mốc 5 phút lưu trọn 5 phút trước đó: 00:00–05:00, 05:00–10:00… Tua qua mốc sẽ không lưu.</p>
      <div className="replay-tools">
        <button type="button" disabled={!started || !hasTime} onClick={saveNow}>Lưu 5 phút vừa rồi</button>
        <button type="button" disabled={!started} onClick={() => markCurrent(mainVideoRef.current)}>Đánh dấu video chính</button>
      </div>
      {clips.length ? <div className="replay-list">
        {clips.map((item) => <div className={`replay-item ${item.id === selected ? "active" : ""}`} key={item.id}>
          <button type="button" onClick={() => openClip(item)} aria-pressed={item.id === selected}>
            {item.automatic ? "Tự lưu" : "Thủ công"} · {time(item.start)}–{time(item.end)}
          </button>
          <button type="button" aria-label={`Xóa đoạn ${time(item.start)}–${time(item.end)}`} onClick={() => {
            if (item.id === selected) setSelected(null);
            setClips((items) => items.filter((value) => value.id !== item.id));
          }}>×</button>
        </div>)}
      </div> : <div className="replay-empty" role="status">Chưa có đoạn xem lại. Phát đến phút 05:00 để lưu đoạn đầu tiên, hoặc bấm lưu thủ công (chưa đủ 5 phút sẽ lưu từ đầu video).</div>}
      {clip && <>
        <div className="replay-heading"><strong>{time(clip.start)}–{time(clip.end)}</strong><button type="button" onClick={() => setSelected(null)}>Đóng xem lại</button></div>
        <ReviewViewer key={clip.id} Player={Player} source={source} annotations={annotations} lineCalls={lineCalls} touchEvents={touchEvents} mediaRef={replayRef} position={position} fps={fps} drawings={clip.drawings || EMPTY_DRAWINGS}
          onDrawingsChange={(drawings) => setClips((items) => items.map((item) => item.id === clip.id ? { ...item, drawings } : item))} />
        <div className="replay-tools">
          <button type="button" onClick={() => step(-1)} aria-label="Lùi một khung hình">−1 khung</button>
          <button type="button" onClick={togglePlayback}>{playing ? "Tạm dừng" : "Phát đoạn"}</button>
          <button type="button" onClick={() => step(1)} aria-label="Tiến một khung hình">+1 khung</button>
          <label>Tốc độ <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
            {[0.25, 0.5, 0.75, 1, 1.5, 2].map((value) => <option key={value} value={value}>{value}×</option>)}
          </select></label>
          <label><input type="checkbox" checked={loop} onChange={(event) => setLoop(event.target.checked)} /> Lặp đoạn</label>
          <button type="button" onClick={() => markCurrent(replayRef.current)}>Đánh dấu khung đang xem</button>
        </div>
        <label className="replay-scrubber">{time(position)}
          <input aria-label="Tua trong đoạn xem lại" type="range" min={clip.start} max={clip.end} step="0.001" value={position} onChange={(event) => seek(Number(event.target.value))} />
          {time(clip.end)}
        </label>
        <div className="review-timeline" aria-label="Các tình huống đã đánh dấu trong đoạn">
          {markers.filter((item) => item.time >= clip.start && item.time <= clip.end).map((item) => <button type="button" key={item.id}
            style={{ left: `${Math.min(98, Math.max(2, (item.time - clip.start) / (clip.end - clip.start) * 100))}%` }}
            aria-label={`${item.label} tại ${time(item.time)}`} title={`${time(item.time)} · ${item.label}`} onClick={() => openMarker(item)}>◆</button>)}
        </div>
        <p>Tiến/lùi khung dựa trên FPS phân tích; khi chưa có FPS, dùng tạm 30 fps.</p>
        <p>Bấm vào khung xem lại rồi dùng Space: phát/dừng · ←/→: từng khung · M: đánh dấu.</p>
      </>}
      {markers.length > 0 && <div className="review-bookmarks">
        <div className="replay-heading"><strong>Tình huống đã đánh dấu ({markers.length}/{MAX_MARKERS})</strong></div>
        <div className="review-marker-list">
          {markers.map((item) => <div className="review-marker-row" key={item.id}>
            <button type="button" aria-pressed={item.id === activeMarker} onClick={() => openMarker(item)}>
              <time>{time(item.time)}.{String(Math.floor(item.time % 1 * 1000)).padStart(3, "0")}</time> · {item.label} <span>· {item.decision}</span>
            </button>
            <button type="button" aria-label={`Xóa dấu tại ${time(item.time)}`} onClick={() => {
              setMarkers((items) => items.filter((value) => value.id !== item.id));
              if (activeMarker === item.id) setActiveMarker(null);
            }}>×</button>
          </div>)}
        </div>
        {marker && <div className="review-decision">
          <strong>Đánh giá thủ công tại {time(marker.time)}</strong>
          <label>Nhãn tình huống<input value={marker.label} maxLength={80} onChange={(event) => updateMarker({ label: event.target.value })} /></label>
          <label>Quyết định trọng tài<select value={marker.decision} onChange={(event) => updateMarker({ decision: event.target.value })}>
            {DECISIONS.map((value) => <option key={value}>{value}</option>)}
          </select></label>
          <label>Ghi chú<textarea rows={2} maxLength={500} value={marker.note} onChange={(event) => updateMarker({ note: event.target.value })} placeholder="Ví dụ: bóng bị che khuất, cần đối chiếu góc camera khác" /></label>
          <p>Đây là quyết định do bạn nhập, chưa phải kết luận tự động của AI.</p>
        </div>}
      </div>}
      <p>Giữ tối đa {MAX_REPLAYS} đoạn gần nhất bằng mốc thời gian, không tạo file video mới. Dấu tình huống, nét vẽ và quyết định chỉ giữ trong phiên. Đóng phiên, tải lại trang hoặc đổi video sẽ xóa toàn bộ.</p>
    </section>
  );
}
