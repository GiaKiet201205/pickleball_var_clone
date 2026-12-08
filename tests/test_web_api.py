"""Kiểm thử tổng hợp người chơi và heatmap từ kết quả pipeline."""
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backend.app.main as api
from backend.app.main import _player_summary, app
from fastapi.testclient import TestClient


def test_player_pairing_and_heatmap():
    people = [
        {"id": 11, "bbox": [0, 100, 30, 140], "ankles_court": [[0.9, 2.0], [1.1, 2.0]]},
        {"id": 12, "bbox": [40, 100, 70, 140], "ankles_court": [[4.9, 2.0], [5.1, 2.0]]},
        {"id": 21, "bbox": [0, 500, 30, 540], "ankles_court": [[0.9, 11.0], [1.1, 11.0]]},
        {"id": 22, "bbox": [40, 500, 70, 540], "ankles_court": [[4.9, 11.0], [5.1, 11.0]]},
    ]
    result = {
        "meta": {"calibrated": True, "height": 720},
        "players": {"0": people, "1": people},
        "events": [
            {"type": "hit", "player_id": 11, "t": 1.0},
            {"type": "hit", "player_id": 22, "t": 2.0},
            {"type": "hit", "player_id": 99, "t": 3.0},
            {"type": "bounce", "t": 4.0},
        ],
    }

    players, events, heatmap = _player_summary(result)

    assert [(player["id"], player["team"]) for player in players] == [
        ("P1", "A"),
        ("P2", "A"),
        ("P3", "B"),
        ("P4", "B"),
    ]
    assert [player["hit_count"] for player in players] == [0, 0, 0, 0]
    assert [event["type"] for event in events] == ["bounce"]
    assert len(heatmap) == 4
    assert sum(cell["count"] for cell in heatmap) == 8

    singles, singles_events, singles_heatmap = _player_summary(result, "singles")
    assert [(player["id"], player["team"]) for player in singles] == [("P1", "A"), ("P2", "B")]
    assert [player["hit_count"] for player in singles] == [0, 0]
    assert [event["type"] for event in singles_events] == ["bounce"]
    assert sum(cell["count"] for cell in singles_heatmap) == 4


def test_upload_validation_and_live_frame_route():
    client = TestClient(app)
    assert client.get("/api/health").json() == {"status": "ok"}

    invalid_mode = client.post(
        "/api/analyze?camera=side&mode=team",
        files={"video": ("match.mp4", b"video", "video/mp4")},
    )
    assert invalid_mode.status_code == 422

    invalid_file = client.post(
        "/api/analyze?camera=side&mode=singles",
        files={"video": ("match.txt", b"video", "text/plain")},
    )
    assert invalid_file.status_code == 415
    assert client.get("/api/analyze/missing/frame").status_code == 404
    with api._jobs_lock:
        api._jobs["frame-test"] = {"id": "frame-test"}
        api._job_frames["frame-test"] = b"jpeg-frame"
    try:
        frame = client.get("/api/analyze/frame-test/frame")
        assert frame.status_code == 200
        assert frame.headers["content-type"] == "image/jpeg"
        assert frame.content == b"jpeg-frame"
    finally:
        with api._jobs_lock:
            api._jobs.pop("frame-test", None)
            api._job_frames.pop("frame-test", None)


def test_upload_starts_live_analysis_without_an_analyze_button():
    client = TestClient(app)
    person = {
        "id": 11,
        "bbox": [40, 480, 100, 550],
        "kpts": [],
        "ankles_court": [None, None],
    }

    def fake_analyze(video, camera, cfg, progress=None, on_frame=None):
        frame_image = np.zeros((720, 1280, 3), dtype=np.uint8)
        on_frame(
            0,
            None,
            [person],
            30,
            {"width": 1280, "height": 720},
            None,
            frame_image,
        )
        return {
            "meta": {
                "cam": camera,
                "view": "side",
                "video": str(video),
                "fps": 30,
                "width": 1280,
                "height": 720,
                "n_frames_processed": 1,
                "calibrated": False,
                "ball_model": "test model",
            },
            "ball": [],
            "players": {"0": [person]},
            "events": [],
        }

    with tempfile.TemporaryDirectory() as temp_dir:
        with patch.object(api, "ROOT", Path(temp_dir)), patch.object(api, "analyze_camera", fake_analyze):
            upload = client.post(
                "/api/analyze?camera=side&mode=singles",
                files={"video": ("match.mp4", b"video", "video/mp4")},
            )
            assert upload.status_code == 202
            job = client.get(f"/api/analyze/{upload.json()['id']}").json()

    assert job["state"] == "completed"
    assert job["result"]["mode"] == "singles"
    assert [player["id"] for player in job["result"]["summary"]["players"]] == ["P1"]
    assert job["result"]["annotations"][0]["players"][0]["id"] == "P1"


if __name__ == "__main__":
    test_player_pairing_and_heatmap()
    test_upload_validation_and_live_frame_route()
    test_upload_starts_live_analysis_without_an_analyze_button()
    print("Web API checks OK")
