"""Bước 1: Trích frame từ video trong data/videos/<cam>/ ra data/frames/<cam>/.
Ví dụ:  python scripts/01_extract_frames.py --cam all --stride 6
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pickvar.config import load_config, path_of, cams_of, ensure_dirs
from pickvar.video_io import list_videos, extract_frames, sanitize


def main():
    cfg = load_config(); ensure_dirs(cfg)
    ex = cfg["extract"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="side", choices=["side", "all"], help="Side camera only")
    ap.add_argument("--video", help="chỉ xử lý 1 file video cụ thể")
    ap.add_argument("--stride", type=int, default=ex["stride"])
    ap.add_argument("--max-frames", type=int, default=ex["max_frames"])
    ap.add_argument("--no-skip-static", action="store_true")
    ap.add_argument("--force", action="store_true", help="trích lại kể cả video đã có frame")
    a = ap.parse_args()

    cams = cams_of(cfg) if a.cam == "all" else [a.cam]
    for cam in cams:
        out = path_of(cfg, "frames") / cam
        vids = [Path(a.video)] if a.video else list_videos(path_of(cfg, "videos") / cam)
        if not vids:
            print(f"[{cam}] Chưa có video trong {path_of(cfg, 'videos') / cam}")
            continue
        for v in vids:
            if not a.force and any(out.glob(f"{sanitize(v.stem)}_*.jpg")):
                print(f"[{cam}] {v.name}: đã có frame, bỏ qua (dùng --force để trích lại)")
                continue
            from tqdm import tqdm
            bar = tqdm(total=100, desc=f"[{cam}] {v.name}", unit="%")
            last = [0]
            def prog(i, n):
                pct = int(100 * i / n) if n else 0
                bar.update(max(0, pct - last[0])); last[0] = max(last[0], pct)
            r = extract_frames(v, out, a.stride, ex["jpg_quality"], not a.no_skip_static and ex["skip_static"],
                               ex["motion_threshold"], a.max_frames, progress=prog)
            bar.close()
            print(f"    -> {r['saved']} ảnh (stride={r['stride']}, {r['fps']:.1f} fps)")
    print("\nXong. Bước tiếp theo:  python scripts/02_prelabel.py   rồi   python scripts/03_label_ball.py --cam side")


if __name__ == "__main__":
    main()
