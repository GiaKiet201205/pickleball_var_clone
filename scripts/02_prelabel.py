
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pickvar.config import load_config, path_of, cams_of, ensure_dirs, resolve


def main():
    cfg = load_config(); ensure_dirs(cfg)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="side", choices=["side", "all"])
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--classes", type=int, nargs="+", default=[32])
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=cfg["train"]["imgsz"])
    ap.add_argument("--device", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    from ultralytics import YOLO
    mp = resolve(a.model) if (resolve(a.model)).exists() else a.model
    model = YOLO(str(mp))
    from tqdm import tqdm
    for cam in (cams_of(cfg) if a.cam == "all" else [a.cam]):
        frames_dir, out_dir = path_of(cfg, "frames") / cam, path_of(cfg, "prelabels") / cam
        imgs = sorted(frames_dir.glob("*.jpg"))
        todo = [p for p in imgs if a.force or not (out_dir / f"{p.stem}.txt").exists()]
        print(f"[{cam}] {len(todo)}/{len(imgs)} ảnh cần pre-label")
        kw = dict(imgsz=a.imgsz, conf=a.conf, classes=a.classes, verbose=False, stream=True)
        if a.device:
            kw["device"] = a.device
        found = 0
        def _batched_predict(paths, bs=8):
            for i in range(0, len(paths), bs):
                yield from model.predict([str(p) for p in paths[i:i + bs]], **kw)

        for p, r in zip(todo, tqdm(_batched_predict(todo, bs=1), total=len(todo))):
            lines = []
            for xywhn, c in zip(r.boxes.xywhn.tolist(), r.boxes.conf.tolist()):
                lines.append("0 {:.6f} {:.6f} {:.6f} {:.6f} {:.4f}".format(*xywhn, c))
            (out_dir / f"{p.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            found += bool(lines)
        print(f"    -> {found}/{len(todo)} ảnh có ứng viên bóng")


if __name__ == "__main__":
    main()
