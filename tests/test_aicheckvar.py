from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from pickvar import aicheckvar as aux
from pickvar.detectors import _classes, BallDetector, PoseTracker
from pickvar.primary_view import PrimaryViewGate

FIX = Path(__file__).parent / 'fixtures'
JPEG = (FIX / 'baseline_court_30.jpg').read_bytes()
FRAME = cv2.imdecode(np.frombuffer(JPEG, np.uint8), cv2.IMREAD_COLOR)


def test_classes():
    model = SimpleNamespace(names=['paddle', 'person', 'ball'])
    assert _classes(model, 'ball', None) == [2]
    assert _classes(model, 'person', [0]) == [1]
    assert _classes(SimpleNamespace(names=['0']), 'ball', None) is None
    with pytest.raises(ValueError):
        _classes(SimpleNamespace(names=['court', 'shoe']), 'ball', None)


def test_real_court_fallback_and_lateral_veto():
    gate = PrimaryViewGate(30)
    gate.aux_court = True
    with patch('pickvar.primary_view.detect_court_from_lines', return_value=None):
        assert gate.update(0, FRAME)
        assert gate.detected.supports['aicheckvar']
    assert aux.court(cv2.imread(str(FIX / 'side_on_court_52.jpg'))) is None
    with patch('pickvar.aicheckvar.court') as fallback:
        gate.update(30, FRAME)
        fallback.assert_not_called()


def test_aux_rejects_weak_shoes_and_ambiguity():
    frame = np.zeros((400, 400, 3), np.uint8)
    players = [{'bbox': [70, 20, 110, 110]}]
    prediction = (100, 100, 40)
    with patch.object(aux, 'balls', return_value=[(100, 100, .36, 4)]) as candidates:
        assert aux.recover_ball(frame, prediction, players) is None
        assert aux.recover_ball(frame, prediction, [])[0] == 100
        candidates.return_value = [(100, 100, .76, 4), (120, 110, .7, 3)]
        assert aux.recover_ball(frame, prediction, []) is None
        candidates.return_value = [(190, 190, .96, 4)]
        assert aux.recover_ball(frame, prediction, []) is None


def test_still_window_per_video():
    memory = aux.StillObjects()
    for i in range(14):
        memory.observe([(10, 10, .9)] * 4)
    assert not memory.stationary(10, 10)
    memory.observe([(11, 12, .8)])
    assert memory.stationary(10, 10)
    assert not aux.StillObjects().stationary(10, 10)
    for i in range(60):
        memory.observe([])
    assert not memory.stationary(10, 10)


def test_real_onnx_adapters_and_recheck():
    ball = BallDetector(aux.ROOT / aux.FILES['ball'], device='cpu')
    assert any(abs(x-564) < 6 and abs(y-401) < 6 for x, y, _ in ball(FRAME))
    pose = aux.ROOT / aux.FILES['pose']
    tracker = PoseTracker(str(pose), person_model=str(pose), device='cpu')
    players = tracker._pose_people(FRAME)
    assert len(players) >= 2 and all(len(p['kpts']) == 17 for p in players)
    assert tracker.pose_model.predict(FRAME)[0].keypoints.xy.shape[1:] == (17, 2)
    assert not ball(np.zeros_like(FRAME))


def test_optional_failure_does_not_crash_primary():
    with patch.dict(aux._sessions, {'court': None, 'ball': None, 'pose': None}):
        assert aux.court(FRAME) is None
        assert aux.people(FRAME) == aux.balls(FRAME) == []


def test_api():
    c = TestClient(app)
    assert c.get('/api/health').json()['analysis_queue_protocol'] == 1
    assert c.get('/api/v1/health').json()['status'] == 'healthy'
    url = '/api/v1/vision/frame'
    headers = {'Content-Type': 'image/jpeg'}
    assert c.post(url, content=b'bad').status_code == 415
    assert c.post(url, content=b'bad', headers=headers).status_code == 422
    assert c.post(url, content=b'x'*(4194304+1), headers=headers).status_code == 413
    data = c.post(url, content=JPEG, headers=headers).json()
    assert len(data['court']) == 4 and data['players'] and data['ball_candidates']
    assert 'verdict' not in data
