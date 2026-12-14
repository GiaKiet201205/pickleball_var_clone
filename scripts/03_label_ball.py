"""Bước 3: Công cụ gán nhãn BÓNG 1 cú click (nhanh hơn nhiều so với kéo ô).

Phím tắt:
  Chuột TRÁI  : đặt tâm bóng            Chuột PHẢI / x : bỏ bóng (ảnh không thấy bóng)
  d hoặc SPACE: lưu + ảnh kế            a : lưu + ảnh trước      f : ảnh kế KHÔNG lưu
  n           : lưu + nhảy tới ảnh chưa duyệt kế tiếp
  + / -       : to/nhỏ ô bóng           q hoặc ESC : lưu + thoát
Ảnh đã bấm d/a/n đều được tính là ĐÃ DUYỆT (kể cả ảnh không có bóng -> nhãn rỗng = ảnh âm tính tốt cho train).
Kính lúp 6x ở góc phải trên giúp click chính xác vào quả bóng nhỏ.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import cv2
import numpy as np
from pickvar.config import load_config, path_of, ensure_dirs

WIN = "Label ball  |  d:next a:prev x:no-ball n:next-unlabeled +/-:size q:quit"


def read_box(path, W, H):
    if not path.exists():
        return None
    best = None
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cx, cy, w, h = (float(v) for v in p[1:5])
        conf = float(p[5]) if len(p) > 5 else 1.0
        if best is None or conf > best[0]:
            best = (conf, cx * W, cy * H, w * W, h * H)
    return list(best[1:]) if best else None


def write_box(path, box, W, H):
    if box is None:
        path.write_text("")
        return
    cx, cy, w, h = box
    cx, cy = min(max(cx, 0), W - 1), min(max(cy, 0), H - 1)
    path.write_text(f"0 {cx / W:.6f} {cy / H:.6f} {w / W:.6f} {h / H:.6f}\n")


def main():
    cfg = load_config(); ensure_dirs(cfg)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="side", choices=["side"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-w", type=int, default=1500)
    ap.add_argument("--max-h", type=int, default=850)
    ap.add_argument("--queue", type=Path, help="Only review the images listed in a mining queue JSON")
    a = ap.parse_args()

    fdir, pdir, ldir = (path_of(cfg, k) / a.cam for k in ("frames", "prelabels", "labels"))
    imgs = sorted(fdir.glob("*.jpg"))
    if a.queue:
        queue=json.loads(a.queue.read_text())
        imgs=[Path(row['image']) for row in queue['items']]
        if any(not p.is_file() or p.parent.resolve()!=fdir.resolve() for p in imgs):
            ap.error('Queue images must exist in the configured frame directory')
    if not imgs:
        print(f"Không có ảnh trong {fdir}. Chạy 01_extract_frames.py trước."); return
    size = [float(cfg["label"]["box_px"])]
    st = {"idx": min(a.start, len(imgs) - 1), "box": None, "mouse": None, "scale": 1.0, "img": None, "W": 0, "H": 0}

    def load(i):
        img = cv2.imread(str(imgs[i]))
        st["img"], st["H"], st["W"] = img, img.shape[0], img.shape[1]
        st["scale"] = min(1.0, a.max_w / st["W"], a.max_h / st["H"])
        lab, pre = ldir / f"{imgs[i].stem}.txt", pdir / f"{imgs[i].stem}.txt"
        st["box"] = read_box(lab if lab.exists() else pre, st["W"], st["H"])
        if st["box"]:
            size[0] = max(st["box"][2], st["box"][3], 6) if not lab.exists() else size[0]

    def save():
        write_box(ldir / f"{imgs[st['idx']].stem}.txt", st["box"], st["W"], st["H"])

    def mouse(ev, x, y, flags, _):
        sx = st["scale"]
        st["mouse"] = (x / sx, y / sx)
        if ev == cv2.EVENT_LBUTTONDOWN:
            st["box"] = [x / sx, y / sx, size[0], size[0]]
        elif ev == cv2.EVENT_RBUTTONDOWN:
            st["box"] = None

    def next_unlabeled(frm):
        for j in list(range(frm + 1, len(imgs))) + list(range(0, frm)):
            if not (ldir / f"{imgs[j].stem}.txt").exists():
                return j
        return frm

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, mouse)
    load(st["idx"])
    while True:
        s, img = st["scale"], st["img"]
        view = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
        if st["box"]:
            cx, cy, w, h = st["box"]
            cv2.rectangle(view, (int((cx - w / 2) * s), int((cy - h / 2) * s)), (int((cx + w / 2) * s), int((cy + h / 2) * s)), (0, 255, 0), 1)
        if st["mouse"]:  # kính lúp
            mx, my = int(st["mouse"][0]), int(st["mouse"][1])
            r = 24
            x0, y0 = max(0, min(mx - r, st["W"] - 2 * r)), max(0, min(my - r, st["H"] - 2 * r))
            crop = img[y0:y0 + 2 * r, x0:x0 + 2 * r]
            if crop.size:
                mag = cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
                c = mag.shape[0] // 2
                cv2.line(mag, (c - 12, c), (c + 12, c), (0, 0, 255), 1); cv2.line(mag, (c, c - 12), (c, c + 12), (0, 0, 255), 1)
                hh, ww = mag.shape[:2]
                if view.shape[0] > hh and view.shape[1] > ww:
                    view[0:hh, view.shape[1] - ww:] = mag
        done = sum((ldir / f"{p.stem}.txt").exists() for p in imgs)
        cv2.putText(view, f"[{st['idx'] + 1}/{len(imgs)}] {imgs[st['idx']].name} | da duyet {done}/{len(imgs)} | box {int(size[0])}px | {'CO bong' if st['box'] else 'KHONG co bong'}",
                    (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(WIN, view)
        k = cv2.waitKey(30) & 0xFF
        if k == 255:
            continue
        ch = chr(k) if k < 128 else ""
        if ch in ("d", " "):
            save(); st["idx"] = min(st["idx"] + 1, len(imgs) - 1); load(st["idx"])
        elif ch == "a":
            save(); st["idx"] = max(st["idx"] - 1, 0); load(st["idx"])
        elif ch == "f":
            st["idx"] = min(st["idx"] + 1, len(imgs) - 1); load(st["idx"])
        elif ch == "n":
            save(); st["idx"] = next_unlabeled(st["idx"]); load(st["idx"])
        elif ch == "x":
            st["box"] = None
        elif ch in ("+", "="):
            size[0] += 2
            if st["box"]: st["box"][2] = st["box"][3] = size[0]
        elif ch == "-":
            size[0] = max(4, size[0] - 2)
            if st["box"]: st["box"][2] = st["box"][3] = size[0]
        elif ch == "q" or k == 27:
            save(); break
    cv2.destroyAllWindows()
    print(f"Đã duyệt {sum((ldir / f'{p.stem}.txt').exists() for p in imgs)}/{len(imgs)} ảnh.")


if __name__ == "__main__":
    main()
