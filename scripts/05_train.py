"""Bước 5: Train detector bóng (YOLO) ở độ phân giải cao.
Ví dụ:  python scripts/05_train.py --data data/dataset/ball_all/dataset.yaml
        python scripts/05_train.py --data ... --model yolo11n.pt --batch 4 --epochs 50
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse, shutil
from pickvar.config import load_config, path_of, resolve


def main():
    cfg = load_config(); t = cfg["train"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(path_of(cfg, "datasets") / "ball_all" / "dataset.yaml"))
    ap.add_argument("--model", default=t["base_model"])
    ap.add_argument("--imgsz", type=int, default=t["imgsz"])
    ap.add_argument("--epochs", type=int, default=t["epochs"])
    ap.add_argument("--batch", type=int, default=t["batch"])
    ap.add_argument("--device", default=t["device"])
    ap.add_argument("--workers", type=int, default=t["workers"])
    ap.add_argument("--name", default="ball")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--output-model",default="models/ball_best.pt",help="Đích checkpoint; dùng models/ball_side_primary.pt để giữ nguyên model Top")
    a = ap.parse_args()

    from ultralytics import YOLO
    runs = path_of(cfg, "runs")
    if a.resume:
        model = YOLO(str(runs / a.name / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(a.model)
        kw = dict(data=str(resolve(a.data)), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, workers=a.workers,
                  project=str(runs), name=a.name, exist_ok=True, patience=t["patience"],
                  scale=t["scale"], degrees=0.0, flipud=0.0, fliplr=0.5, close_mosaic=10, plots=True)
        if a.device:
            kw["device"] = a.device
        model.train(**kw)
    best = runs / a.name / "weights" / "best.pt"
    if best.exists():
        dst = resolve(a.output_model)
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(best, dst)
        print(f"\nĐã lưu model: {dst}\nBước tiếp:  python scripts/06_calibrate_court.py --cam side")


if __name__ == "__main__":
    main()
