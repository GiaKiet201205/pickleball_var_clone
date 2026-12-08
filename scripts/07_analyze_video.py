"""Bước 7: Chạy VAR trên video thi đấu (1 hoặc 2 camera).
Ví dụ 2 camera:  python scripts/07_analyze_video.py --side data/videos/side/tran1.mp4 --top data/videos/top/tran1.mp4 --offset 0.0 --name tran1
Ví dụ 1 camera:  python scripts/07_analyze_video.py --top data/videos/top/tran1.mp4 --name tran1_top
--offset: top_time = side_time + offset (giây) - độ lệch đồng bộ giữa 2 camera.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pickvar.config import load_config, path_of, ensure_dirs, resolve
from pickvar.court import CourtHomography
from pickvar.pipeline import analyze_camera
from pickvar.events import fuse_cams
from pickvar.store import save_json, save_sqlite


def main():
    cfg = load_config(); ensure_dirs(cfg)
    ap = argparse.ArgumentParser()
    ap.add_argument("--side"); ap.add_argument("--top")
    ap.add_argument("--strict-var", action="store_true", help="Withhold uncertified legacy 2D decisions")
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--name", default="match")
    ap.add_argument("--ball-model", default=None)
    ap.add_argument("--no-pose", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0, help="chỉ xử lý N frame đầu (chạy thử)")
    ap.add_argument("--device", default="")
    ap.add_argument("--save-video", action="store_true", help="xuất video có overlay (outputs/<name>/<cam>_annotated.mp4)")
    ap.add_argument("--sqlite", action="store_true", help="lưu chuỗi toạ độ vào SQLite")
    ap.add_argument('--reuse-calibration', action='store_true', help='Chỉ dùng khi video cùng camera/sân đã hiệu chuẩn')
    a = ap.parse_args()
    cfg['analyze']['reuse_calibration'] = a.reuse_calibration
    if a.strict_var:
        cfg['analyze']['court']['strict_var'] = True
    if not (a.side or a.top):
        raise SystemExit("Cần ít nhất --side hoặc --top")

    from tqdm import tqdm
    out = path_of(cfg, "outputs") / a.name; out.mkdir(parents=True, exist_ok=True)
    result = {"name": a.name, "offset_s": a.offset, "cams": {}}
    Hs = {}
    for cam, vp in (("side", a.side), ("top", a.top)):
        if not vp:
            continue
        bar = tqdm(total=1, desc=f"[{cam}] phân tích", unit="frame")
        def prog(i, n, bar=bar):
            bar.total = n; bar.n = i; bar.refresh()
        r = analyze_camera(vp, cam, cfg, ball_model=a.ball_model, use_pose=not a.no_pose, max_frames=a.max_frames, device=a.device or None, progress=prog)
        bar.close()
        result["cams"][cam] = r
        cal = Path(r['meta']['calibration_source']) if r['meta'].get('calibration_source') else path_of(cfg, "calibration") / f"{cam}.json"
        Hs[cam] = CourtHomography.load(cal) if r['meta']['calibrated'] and cal.exists() else None
        nb = sum(e["type"] == "bounce" for e in r["events"])
        print(f"    bóng: {len(r['ball'])} frame | bounce: {nb}")
    if "side" in result["cams"] and "top" in result["cams"]:
        result["fused"] = fuse_cams(result["cams"]["side"], result["cams"]["top"], Hs["side"], Hs["top"], a.offset, cfg)
    else:
        only = next(iter(result["cams"].values()))
        result["fused"] = [{"t": e["t"], "source": only["meta"]["cam"], "final": {k: e[k] for k in ("court_xy", "verdict", "signed_dist_m", "close_call") if k in e},
                            "confidence": e["confidence"]} for e in only["events"] if e["type"] == "bounce" and "verdict" in e]
    if cfg["analyze"]["court"].get("strict_var", False):
        result["var_mode"] = "strict_review_only"
    save_json(result, out / "result.json")
    if a.sqlite:
        save_sqlite(result, out / "match.db", a.name)
    if a.save_video:
        import cv2
        from pickvar.viz import Overlay
        for cam, r in result["cams"].items():
            cap = cv2.VideoCapture(r["meta"]["video"]); fps = r["meta"]["fps"]
            vw = cv2.VideoWriter(str(out / f"{cam}_annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (r["meta"]["width"], r["meta"]["height"]))
            ov = Overlay(r, Hs.get(cam))
            for f in tqdm(range(r["meta"]["n_frames_processed"]), desc=f"[{cam}] xuất video"):
                ok, fr = cap.read()
                if not ok: break
                vw.write(ov.draw(fr, f))
            vw.release(); cap.release()
    print(f"\nKết quả: {out / 'result.json'}")
    print("Xem lại bằng giao diện trọng tài:  streamlit run app/streamlit_app.py  (tab 'Trọng tài')")
    for fb in result["fused"]:
        fin = fb.get("final") or {}
        print(f"  t={fb['t']:7.2f}s  {fin.get('verdict','?'):>3}  {fin.get('court_xy')}  {'(sát vạch)' if fin.get('close_call') else ''}{'  [CẦN XEM LẠI]' if fb.get('needs_review') else ''}")


if __name__ == "__main__":
    main()
