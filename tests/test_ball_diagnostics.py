import importlib.util
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest
from pickvar.detectors import BallDetector
from pickvar.tracker import BallTracker


def test_tiles_map_coordinates_and_deduplicate():
    detector=BallDetector.__new__(BallDetector)
    detector.imgsz=1536
    detector.configure_ball_search({"ball_tiles":True,"ball_tile_imgsz":960})
    detector._predict=MagicMock(side_effect=[[],[(10,20,.8)],[],[],[(10,20,.7)]])
    pts=detector.model_candidates(np.zeros((100,200,3),np.uint8))
    assert len(pts)==2
    assert (10.,20.,.8) in pts
    assert (90.,60.,.7) in pts
    assert detector.last_detection_stats["tile_candidates"]==2


def test_tracker_gate_scales_and_acquisition_prefers_moving_object():
    tracker=BallTracker(gate_px=80,prefer_motion_on_acquire=True)
    tracker.set_frame_size(1920,1080)
    assert tracker.gate_px==120
    assert tracker.update(0,[(20.,20.,.99),(100.,100.,.6)]) is None
    ball=tracker.update(1,[(20.,20.,.99),(115.,100.,.6)])
    assert ball["state"]=="det" and ball["x"]==115.


def test_missing_weights_does_not_fallback(tmp_path):
    with pytest.raises(FileNotFoundError):
        BallDetector(tmp_path/"missing.pt")


def test_dataset_split_is_video_disjoint():
    path=Path(__file__).resolve().parents[1]/"scripts"/"04_prepare_dataset.py"
    spec=importlib.util.spec_from_file_location("prepare_video_split",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    groups={"indoor":[1,2],"broadcast":[3,4],"drone":[5,6]}
    split=module.split_videos(groups,val_videos=["indoor"])
    assert split["val"]==["indoor"]
    assert set(split["train"])=={"broadcast","drone"}
    with pytest.raises(ValueError):module.split_videos({"only_video":[1,2]})
