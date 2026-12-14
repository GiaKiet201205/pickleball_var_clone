import { useEffect, useRef, useState } from "react";
import { imagePoint, MAX_DRAWINGS, onReviewFrame } from "./review.mjs";

export default function ReviewViewer({ Player, source, annotations, mediaRef, position, fps, drawings, onDrawingsChange,lineCalls=null,touchEvents=[] }) {
  const viewportRef = useRef(null);
  const layerRef = useRef(null);
  const gesture = useRef(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [tool, setTool] = useState("move");
  const [draft, setDraft] = useState(null);
  const [size, setSize] = useState({ width: 1920, height: 1080 });

  useEffect(() => {
    const video = mediaRef.current;
    const resize = () => setSize({ width: video.videoWidth || 1920, height: video.videoHeight || 1080 });
    resize();
    video.addEventListener("loadedmetadata", resize);
    return () => video.removeEventListener("loadedmetadata", resize);
  }, [mediaRef, source]);

  function changeZoom(value) {
    setZoom(Math.max(1, Math.min(6, value)));
    setPan({ x: 0, y: 0 });
  }

  function point(event) {
    return imagePoint(event.clientX, event.clientY, layerRef.current.getBoundingClientRect(), size.width, size.height);
  }

  function pointerDown(event) {
    if (event.button !== 0) return;
    const start = point(event);
    if (!start) return;
    event.currentTarget.focus();
    event.currentTarget.setPointerCapture(event.pointerId);
    if (tool === "move") gesture.current = { x: event.clientX, y: event.clientY, pan };
    else {
      mediaRef.current.pause();
      const drawing = { tool, start, end: start, time: mediaRef.current.currentTime };
      gesture.current = { drawing };
      setDraft(drawing);
    }
  }

  function pointerMove(event) {
    const active = gesture.current;
    if (!active) return;
    if (active.drawing) {
      const end = point(event);
      if (end) {
        active.drawing = { ...active.drawing, end };
        setDraft(active.drawing);
      }
    } else {
      const bounds = viewportRef.current.getBoundingClientRect();
      const maxX = bounds.width * (zoom - 1) / 2;
      const maxY = bounds.height * (zoom - 1) / 2;
      setPan({
        x: Math.max(-maxX, Math.min(maxX, active.pan.x + event.clientX - active.x)),
        y: Math.max(-maxY, Math.min(maxY, active.pan.y + event.clientY - active.y)),
      });
    }
  }

  function pointerUp(event) {
    const drawing = gesture.current?.drawing;
    if (drawing && event.type !== "pointercancel" && Math.hypot(drawing.end[0] - drawing.start[0], drawing.end[1] - drawing.start[1]) > 2) {
      onDrawingsChange([...drawings, drawing].slice(-MAX_DRAWINGS));
    }
    gesture.current = null;
    setDraft(null);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
  }

  const visible = drawings.filter((drawing) => onReviewFrame(drawing, position, fps));
  const strokeWidth = Math.max(size.width, size.height) / 450;
  return <>
    <div className="replay-tools" role="group" aria-label="Phóng to và vẽ phân tích">
      <button type="button" onClick={() => changeZoom(zoom - 0.5)} disabled={zoom <= 1} aria-label="Thu nhỏ">−</button>
      <span className="review-zoom">{zoom.toFixed(1)}×</span>
      <button type="button" onClick={() => changeZoom(zoom + 0.5)} disabled={zoom >= 6} aria-label="Phóng to">+</button>
      <button type="button" onClick={() => changeZoom(1)}>Về toàn cảnh</button>
      {[["move", "Kéo hình"], ["line", "Đường thẳng"], ["circle", "Vòng tròn"], ["arrow", "Mũi tên"]].map(([value, label]) =>
        <button type="button" key={value} aria-pressed={tool === value} onClick={() => setTool(value)}>{label}</button>)}
      <button type="button" disabled={!visible.length} onClick={() => onDrawingsChange(drawings.filter((drawing) => !onReviewFrame(drawing, position, fps)))}>Xóa nét tại khung này</button>
    </div>
    <div ref={viewportRef} className={`video-frame replay-frame review-viewport ${tool === "move" ? "pan-tool" : "draw-tool"}`} tabIndex={0} aria-label="Khung xem lại: phóng to rồi kéo hình, hoặc chọn công cụ để vẽ"
      onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp} onPointerCancel={pointerUp} onLostPointerCapture={() => { gesture.current = null; setDraft(null); }}>
      <div ref={layerRef} className="review-layer" style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}>
        <Player source={source} annotations={annotations} lineCalls={lineCalls} touchEvents={touchEvents} mediaRef={mediaRef} controls={false} />
        <svg className="review-drawings" viewBox={`0 0 ${size.width} ${size.height}`} aria-label="Nét phân tích thủ công">
          {[...visible, ...(draft ? [draft] : [])].map((drawing, index) => {
            const [x1, y1] = drawing.start, [x2, y2] = drawing.end;
            const angle = Math.atan2(y2 - y1, x2 - x1);
            const head = strokeWidth * 5;
            return <g key={index} fill="none" stroke="#ff5252" strokeWidth={strokeWidth} strokeLinecap="round" strokeLinejoin="round">
              {drawing.tool === "circle" ? <ellipse cx={(x1 + x2) / 2} cy={(y1 + y2) / 2} rx={Math.abs(x2 - x1) / 2} ry={Math.abs(y2 - y1) / 2} /> : <>
                <line x1={x1} y1={y1} x2={x2} y2={y2} />
                {drawing.tool === "arrow" && <path d={`M ${x2 - head * Math.cos(angle - Math.PI / 6)} ${y2 - head * Math.sin(angle - Math.PI / 6)} L ${x2} ${y2} L ${x2 - head * Math.cos(angle + Math.PI / 6)} ${y2 - head * Math.sin(angle + Math.PI / 6)}`} />}
              </>}
            </g>;
          })}
        </svg>
      </div>
    </div>
    <p>Chọn công cụ rồi kéo để vẽ; video sẽ tạm dừng. Nét chỉ hiện tại khung đã vẽ. Giữ tối đa {MAX_DRAWINGS} nét mỗi đoạn.</p>
  </>;
}
