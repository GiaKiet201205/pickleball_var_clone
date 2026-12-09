"""Bước 6: Hiệu chuẩn sân (Court Calibration) - làm MỘT LẦN cho mỗi camera cố định.
Click lần lượt các điểm mốc của sân trên ảnh (cần >= 4 điểm, càng nhiều càng chính xác, nên 8-12).
LƯU Ý: click vào mép NGOÀI của vạch (vì kích thước sân tính tới mép ngoài).

Phím:  chuột TRÁI = chọn điểm hiện tại   s = bỏ qua điểm này (không nhìn thấy)   u = hoàn tác
       ENTER/c = tính Homography (khi >= 4 điểm)   q/ESC = thoát
Ví dụ: python scripts/06_calibrate_court.py --cam side
       python scripts/06_calibrate_court.py --cam side --video data/videos/side/tran1.mp4 --frame 300
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import cv2
import numpy as np
from pickvar.config import load_config, path_of, ensure_dirs
from pickvar.court import LANDMARKS, fit_homography, draw_court_on_image, render_court_map
from pickvar.video_io import list_videos
from pickvar.calibration_registry import register_calibration

WIN = "Calibrate: click landmark (s=skip u=undo ENTER=compute q=quit)"


def main():
    cfg = load_config(); ensure_dirs(cfg)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="side", choices=["side"])
    ap.add_argument("--video"); ap.add_argument("--image"); ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--max-w", type=int, default=1500); ap.add_argument("--max-h", type=int, default=850)
    a = ap.parse_args()

    if a.image:
        img = cv2.imread(a.image)
    else:
        vp = Path(a.video) if a.video else (list_videos(path_of(cfg, "videos") / a.cam) or [None])[0]
        if vp is None:
            raise SystemExit(f"Không có video nào trong data/videos/{a.cam}/ (hoặc truyền --video / --image)")
        cap = cv2.VideoCapture(str(vp)); cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
        ok, img = cap.read(); cap.release()
        if not ok:
            raise SystemExit("Không đọc được frame.")
    H0, W0 = img.shape[:2]
    scale = min(1.0, a.max_w / W0, a.max_h / H0)
    pts, cur, mouse = [], [0], [None]    # pts: list (landmark_idx, x, y) theo ảnh gốc

    def mcb(ev, x, y, flags, _):
        mouse[0] = (x / scale, y / scale)
        if ev == cv2.EVENT_LBUTTONDOWN and cur[0] < len(LANDMARKS):
            pts.append((cur[0], x / scale, y / scale)); cur[0] += 1

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE); cv2.setMouseCallback(WIN, mcb)
    print("Danh sách điểm mốc (xem sơ đồ cửa sổ 'Court diagram'):")
    for lm in LANDMARKS:
        print(f"  {lm['id']:>2}. {lm['desc']}")
    print("\nQuy ước: baseline A là đầu sân bạn chọn; đứng ở A nhìn về lưới: biên TRÁI là X=0. "
          "Giữ quy ước cố định cho camera Side.\n")
    while True:
        view = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img.copy()
        for (i, x, y) in pts:
            p = (int(x * scale), int(y * scale))
            cv2.circle(view, p, 4, (0, 0, 255), -1); cv2.putText(view, str(LANDMARKS[i]["id"]), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if mouse[0]:
            mx, my = int(mouse[0][0]), int(mouse[0][1]); r = 20
            x0, y0 = max(0, min(mx - r, W0 - 2 * r)), max(0, min(my - r, H0 - 2 * r))
            crop = img[y0:y0 + 2 * r, x0:x0 + 2 * r]
            if crop.size:
                mag = cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST); c = mag.shape[0] // 2
                cv2.line(mag, (c - 10, c), (c + 10, c), (0, 0, 255), 1); cv2.line(mag, (c, c - 10), (c, c + 10), (0, 0, 255), 1)
                view[0:mag.shape[0], view.shape[1] - mag.shape[1]:] = mag
        msg = "Da chon du" if cur[0] >= len(LANDMARKS) else f"Click diem so {LANDMARKS[cur[0]]['id']}: {LANDMARKS[cur[0]]['name']}"
        cv2.putText(view, f"{msg}   ({len(pts)} diem)", (10, view.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.imshow(WIN, view)
        cv2.imshow("Court diagram", render_court_map(px_per_m=42, number_landmarks=True, highlight_id=LANDMARKS[cur[0]]["id"] if cur[0] < len(LANDMARKS) else None))
        k = cv2.waitKey(30) & 0xFF
        ch = chr(k) if 0 < k < 128 else ""
        if ch == "s":
            cur[0] = min(cur[0] + 1, len(LANDMARKS))
        elif ch == "u" and pts:
            cur[0] = pts.pop()[0]
        elif k in (13, 10) or ch == "c":
            if len(pts) < 4:
                print("Cần >= 4 điểm."); continue
            ch_, err = fit_homography([(x, y) for _, x, y in pts], [LANDMARKS[i]["xy"] for i, _, _ in pts])
            print("\nSai số từng điểm (cm):")
            for (i, _, _), e in zip(pts, err):
                print(f"  điểm {LANDMARKS[i]['id']:>2} {LANDMARKS[i]['name']:<16} {e:5.1f} cm" + ("   <-- click lại điểm này?" if e > 4 else ""))
            if len(pts) == 4:
                print("  (Chỉ 4 điểm: sai số luôn ~0 nên KHÔNG kiểm chứng được. Nên click thêm 4-8 điểm.)")
            prev = draw_court_on_image(img.copy(), ch_, (0, 255, 255), 2)
            pv = cv2.resize(prev, None, fx=scale, fy=scale) if scale < 1 else prev
            cv2.putText(pv, f"Sai so TB {err.mean():.1f}cm max {err.max():.1f}cm | y=LUU  n=lam lai  q=thoat", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Preview", pv)
            while True:
                kk = chr(cv2.waitKey(0) & 0xFF)
                if kk == "y":
                    out = path_of(cfg, "calibration")
                    ch_.meta = {"cam": a.cam, "image_size": [W0, H0], "rms_cm": float(np.sqrt((err ** 2).mean())), "max_cm": float(err.max()),
                                "points": [{"id": LANDMARKS[i]["id"], "name": LANDMARKS[i]["name"], "image": [x, y], "court": list(LANDMARKS[i]["xy"])} for i, x, y in pts]}
                    if not a.image:
                        register_calibration(ch_, vp, a.cam, [W0,H0], out, a.frame)
                    ch_.save(out / f"{a.cam}.json"); cv2.imwrite(str(out / f"{a.cam}_overlay.png"), prev)
                    print(f"\nĐã lưu {out / (a.cam + '.json')}"); cv2.destroyAllWindows(); return
                if kk in ("n", "q"):
                    break
            cv2.destroyWindow("Preview")
            if kk == "q":
                break
        elif ch == "q" or k == 27:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
