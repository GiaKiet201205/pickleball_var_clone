"""Read-only diagnostics. No camera URLs, callbacks or shared video state."""
import io
from pathlib import Path
import threading

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from PIL import Image
from PIL.JpegImagePlugin import JpegImageFile
from starlette.concurrency import run_in_threadpool

from pickvar import aicheckvar as aux
from pickvar.config import load_config

router = APIRouter(prefix='/api/v1', tags=['AICheckVAR'])
_preview = threading.BoundedSemaphore(1)


@router.get('/health')
def health():
    a = load_config()['analyze']
    states = aux.status()
    return dict(status='degraded' if any(v in ('missing', 'failed') for v in states.values())
                else 'healthy', version='1.0.0', service='Pickleball VAR',
                cpuOptimization={'intraOpNumThreads': 2}, models=states,
                selected={'ball': Path(a['ball_model']).name,
                          'pose': Path(a['pose_model']).name,
                          'person': Path(a['player']['person_model']).name},
                features=a.get('aicheckvar', {}))


def inspect_frame(data):
    try:
        with JpegImageFile(io.BytesIO(data)) as im:
            if im.width * im.height > 8_500_000 or min(im.size) < 32:
                raise HTTPException(413, 'Unsupported image dimensions')
            frame = cv2.cvtColor(np.asarray(im.convert('RGB')), cv2.COLOR_RGB2BGR)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, 'Invalid JPEG') from exc
    court = aux.court(frame)
    players = aux.people(frame)
    candidates = []
    for x, y, score, radius in aux.balls(frame):
        # Proximity is context only. No paddle box or line call from a still.
        near_wrist = any(c >= .3 and np.hypot(x-u, y-v) <= max(12., .25*(p['bbox'][3]-p['bbox'][1]))
                         for p in players for u, v, c in p['kpts'][9:11])
        candidates.append(dict(center=[x, y], confidence=score, radius=radius, near_wrist=near_wrist))
    if 'failed' in aux.status().values():
        raise HTTPException(503, 'AICheckVAR unavailable')
    return dict(width=frame.shape[1], height=frame.shape[0], players=players,
                court=court.corners.tolist() if court else None, ball_candidates=candidates)


@router.post('/vision/frame')
async def frame_preview(request: Request):
    if request.headers.get('content-type', '').split(';')[0].lower() != 'image/jpeg':
        raise HTTPException(415, 'Expected image/jpeg')
    if not _preview.acquire(blocking=False):
        raise HTTPException(429, 'Preview busy')
    try:
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > 4 * 1024**2:
                raise HTTPException(413, 'JPEG exceeds 4 MiB')
            data.extend(chunk)
        return await run_in_threadpool(inspect_frame, data)
    finally:
        _preview.release()
