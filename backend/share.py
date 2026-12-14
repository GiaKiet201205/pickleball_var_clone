"""Serve the built web UI and API through one origin for temporary sharing."""
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from backend.app.main import app

dist = Path(__file__).resolve().parents[1] / 'frontend' / 'dist'
if not (dist / 'index.html').is_file():
    raise RuntimeError('Build the frontend first: cd frontend && npm run build')
# Register after all API routes so /api/live retains its WebSocket handler.
app.mount('/', StaticFiles(directory=dist, html=True), name='web')
