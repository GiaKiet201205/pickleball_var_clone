"""Giao diện web Pickleball VAR:  streamlit run app/streamlit_app.py
7 tab đi theo đúng quy trình: Video -> Frame -> Nhãn -> Train -> Sân -> Phân tích -> Trọng tài."""
import os
import subprocess
import sys
from pathlib import Path
import time, subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import pandas as pd
import streamlit as st

from pickvar.config import load_config, path_of, cams_of, ensure_dirs
from pickvar.court import CourtHomography, render_court_map
from pickvar.store import load_json
from pickvar.video_io import VIDEO_EXTS, extract_frames, list_videos, video_info
from pickvar.viz import Overlay

st.set_page_config(page_title="Pickleball VAR", page_icon="🏓", layout="wide")
cfg = load_config()
ensure_dirs(cfg)
CAMS = cams_of(cfg)
PY = sys.executable


def run_cmd(cmd, box):
    """Chạy script con và hiển thị log trực tiếp."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", env=env)
    lines = []
    for line in proc.stdout:
        lines.append(line.rstrip())
        box.code("\n".join(lines[-22:]))
    proc.wait()
    (st.success if proc.returncode == 0 else st.error)("Hoàn tất." if proc.returncode == 0 else f"Lỗi (mã {proc.returncode}) - xem log phía trên.")
    return proc.returncode


def launch_gui(cmd):
    """Mở công cụ cửa sổ OpenCV trên chính máy đang chạy app (gán nhãn / hiệu chuẩn)."""
    subprocess.Popen(cmd, cwd=ROOT)
    st.info("Đã mở cửa sổ công cụ trên máy tính của bạn (có thể nằm sau cửa sổ trình duyệt).")


@st.cache_data
def get_result(path: str, mtime: float):
    return load_json(path)


st.title("🏓 Pickleball VAR")
tabs = st.tabs(["1️⃣ Video", "2️⃣ Frame", "3️⃣ Gán nhãn", "4️⃣ Train", "5️⃣ Sân", "6️⃣ Phân tích", "7️⃣ Trọng tài"])

# ---------------------------------------------------------------- 1. Video
with tabs[0]:
    st.write("Tải video thi đấu lên theo từng camera. File được lưu vào `data/videos/<camera>/`.")
    cols = st.columns(len(CAMS))
    for col, cam in zip(cols, CAMS):
        with col:
            st.subheader(f"Camera: {cam}")
            st.caption(cfg["cameras"][cam]["description"])
            ups = st.file_uploader("Tải video", type=[e.strip(".") for e in sorted(VIDEO_EXTS)],
                                   accept_multiple_files=True, key=f"up_{cam}")
            for up in ups or []:
                dst = path_of(cfg, "videos") / cam / up.name
                if not dst.exists():
                    dst.write_bytes(up.getbuffer())
                    st.success(f"Đã lưu {up.name}")
            for v in list_videos(path_of(cfg, "videos") / cam):
                try:
                    i = video_info(v)
                    st.write(f"🎞️ **{v.name}** · {i['width']}×{i['height']} · {i['fps']:.0f} fps · {i['duration_s'] / 60:.1f} phút")
                    if i["fps"] < 55:
                        st.caption("⚠️ <60 fps: bắt thời điểm bóng chạm đất sẽ kém chính xác. Nên quay 60–120 fps.")
                except Exception as e:
                    st.write(f"{v.name}: lỗi đọc ({e})")

# ---------------------------------------------------------------- 2. Frame
with tabs[1]:
    c1, c2, c3, c4 = st.columns(4)
    cam = c1.selectbox("Camera", CAMS, key="ex_cam")
    stride = c2.number_input("Stride (lấy 1 frame / N frame)", 1, 120, cfg["extract"]["stride"])
    maxf = c3.number_input("Tối đa ảnh / video (0 = không giới hạn)", 0, 100000, 0)
    skip = c4.checkbox("Bỏ frame tĩnh", cfg["extract"]["skip_static"])
    if st.button("Trích frame", type="primary"):
        for v in list_videos(path_of(cfg, "videos") / cam):
            bar = st.progress(0.0, text=v.name)
            r = extract_frames(v, path_of(cfg, "frames") / cam, stride, cfg["extract"]["jpg_quality"], skip,
                               cfg["extract"]["motion_threshold"], maxf,
                               progress=lambda i, n, bar=bar: bar.progress(min(1.0, i / n) if n else 0.0))
            bar.progress(1.0, text=f"{v.name}: {r['saved']} ảnh")
    frames = sorted((path_of(cfg, "frames") / cam).glob("*.jpg"))
    st.write(f"Hiện có **{len(frames)}** ảnh trong `data/frames/{cam}/`. Gợi ý: ~1.500–3.000 ảnh đã gán nhãn cho mỗi camera.")
    if frames:
        step = max(1, len(frames) // 6)
        for col, p in zip(st.columns(6), frames[::step][:6]):
            col.image(str(p), caption=p.name)

# ---------------------------------------------------------------- 3. Gán nhãn
with tabs[2]:
    st.write("**Quy trình nhanh:** Pre-label tự động → mở công cụ → sửa/duyệt từng ảnh bằng 1 cú click → lặp lại với model đã train.")
    st.code("Chuột trái: đặt tâm bóng | Chuột phải / x: không có bóng | d/Space: lưu+ảnh kế | a: ảnh trước | n: ảnh chưa duyệt kế | +/-: cỡ ô | q: thoát", language="text")
    for cam in CAMS:
        n_f = len(list((path_of(cfg, "frames") / cam).glob("*.jpg")))
        n_p = len(list((path_of(cfg, "prelabels") / cam).glob("*.txt")))
        n_l = len(list((path_of(cfg, "labels") / cam).glob("*.txt")))
        st.subheader(f"Camera {cam}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Ảnh", n_f); m2.metric("Pre-label", n_p); m3.metric("Đã duyệt", n_l)
        b1, b2 = st.columns(2)
        if b1.button(f"Pre-label tự động ({cam})", key=f"pl_{cam}"):
            run_cmd([PY, "scripts/02_prelabel.py", "--cam", cam], st.empty())
        if b2.button(f"Mở công cụ gán nhãn ({cam})", key=f"lb_{cam}"):
            launch_gui([PY, "scripts/03_label_ball.py", "--cam", cam])

# ---------------------------------------------------------------- 4. Train
with tabs[3]:
    t = cfg["train"]
    c1, c2, c3, c4 = st.columns(4)
    cams_sel = c1.multiselect("Camera đưa vào dataset", CAMS, default=CAMS)
    ds_name = c2.text_input("Tên dataset", "ball_all")
    base = c3.selectbox("Model nền", ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"], index=1)
    imgsz = c4.selectbox("imgsz", [960, 1280, 1536], index=1)
    c5, c6 = st.columns(2)
    epochs = c5.number_input("Epochs", 1, 500, t["epochs"])
    batch = c6.number_input("Batch (−1 = tự chọn)", -1, 64, t["batch"])
    if st.button("① Tạo dataset"):
        run_cmd([PY, "scripts/04_prepare_dataset.py", "--cams", *cams_sel, "--name", ds_name], st.empty())
    if st.button("② Train", type="primary"):
        run_cmd([PY, "scripts/05_train.py", "--data", f"data/dataset/{ds_name}/dataset.yaml", "--model", base,
                 "--imgsz", str(imgsz), "--epochs", str(epochs), "--batch", str(batch)], st.empty())
    if st.button("③ Đóng gói dataset thành zip (mang lên Colab/Kaggle)"):
        run_cmd([PY, "scripts/08_make_zip.py", "dataset", "--name", ds_name], st.empty())
        st.caption("File zip nằm trong thư mục `outputs/`.")
    mp = path_of(cfg, "models") / "ball_best.pt"
    st.write("Model bóng:", f"✅ `{mp.name}` ({mp.stat().st_size / 1e6:.1f} MB)" if mp.exists() else "❌ chưa có")

# ---------------------------------------------------------------- 5. Sân
with tabs[4]:
    st.write("Hiệu chuẩn **một lần** cho mỗi camera cố định: click ≥4 điểm mốc (nên 8–12) trên ảnh. Click vào **mép ngoài** của vạch.")
    for cam in CAMS:
        cj = path_of(cfg, "calibration") / f"{cam}.json"
        st.subheader(f"Camera {cam}")
        vids = list_videos(path_of(cfg, "videos") / cam)
        if cj.exists():
            meta = CourtHomography.load(cj).meta
            st.success(f"Đã hiệu chuẩn · sai số RMS {meta.get('rms_cm', 0):.1f} cm · {len(meta.get('points', []))} điểm")
            ov = path_of(cfg, "calibration") / f"{cam}_overlay.png"
            if ov.exists():
                st.image(str(ov), caption="Vạch sân chiếu ngược lên ảnh - phải khớp với vạch thật")
        else:
            st.warning("Chưa hiệu chuẩn")
        if vids:
            vsel = st.selectbox("Video lấy khung hình", [v.name for v in vids], key=f"cv_{cam}")
            fr = st.number_input("Số thứ tự frame", 0, 10 ** 7, 0, key=f"cf_{cam}")
            if st.button(f"Mở công cụ hiệu chuẩn ({cam})", key=f"cb_{cam}"):
                launch_gui([PY, "scripts/06_calibrate_court.py", "--cam", cam, "--video",
                            str(path_of(cfg, "videos") / cam / vsel), "--frame", str(int(fr))])

# ---------------------------------------------------------------- 6. Phân tích
with tabs[5]:
    NONE = "(không dùng)"
    side_v = st.selectbox("Video camera SIDE", [NONE] + [v.name for v in list_videos(path_of(cfg, "videos") / "side")]) if "side" in CAMS else NONE
    c1, c3 = st.columns(2)
    name = c1.text_input("Tên lần phân tích", "tran1")
    maxf = c3.number_input("Chỉ chạy N frame đầu (0 = hết video)", 0, 10 ** 7, 0)
    c4, c5 = st.columns(2)
    use_pose = c4.checkbox("Nhận diện khung xương (kiểm tra chân/Kitchen)", True)
    save_vid = c5.checkbox("Xuất video có overlay", False)
    reuse_calibration = st.checkbox("Dùng hiệu chuẩn sân đã lưu cho đúng camera này", False)
    if st.button("▶ Chạy phân tích", type="primary"):
        cmd = [PY, "scripts/07_analyze_video.py", "--name", name, "--max-frames", str(int(maxf)), "--sqlite"]
        if side_v != NONE:
            cmd += ["--side", str(path_of(cfg, "videos") / "side" / side_v)]
        if not use_pose:
            cmd.append("--no-pose")
        if save_vid:
            cmd.append("--save-video")
        if reuse_calibration:
            cmd.append('--reuse-calibration')
        if side_v == NONE:
            st.error("Chọn ít nhất 1 video.")
        else:
            out_dir = path_of(cfg, "outputs")
            for cam_name in ("side",):
                p = out_dir / f"_live_{cam_name}.jpg"
                if p.exists():
                    p.unlink()

            slot_side = st.empty()
            status_box = st.empty()

            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            while proc.poll() is None:
                p_side = out_dir / "_live_side.jpg"
                if p_side.exists():
                    try:
                        slot_side.image(str(p_side), caption="Camera SIDE (đang quét)")
                    except Exception:
                        pass
                time.sleep(0.25)

            logs = proc.stdout.read() if proc.stdout else ""
            if proc.returncode == 0:
                status_box.success("Phân tích hoàn tất! Chuyển sang tab 'Trọng tài' để xem kết quả chi tiết.")
            else:
                status_box.error(f"Lỗi khi phân tích (mã {proc.returncode}):\n{logs}")

# ---------------------------------------------------------------- 7. Trọng tài
with tabs[6]:
    results = sorted(path_of(cfg, "outputs").glob("*/result.json"))
    if not results:
        st.info("Chưa có kết quả. Chạy tab 'Phân tích' trước.")
    else:
        rp = st.selectbox("Kết quả", results, format_func=lambda p: p.parent.name)
        res = get_result(str(rp), rp.stat().st_mtime)
        left, right = st.columns([2, 1])
        fused = res.get("fused", [])
        with right:
            st.subheader("Điểm chạm đất")
            pts = [fb["final"] for fb in fused if fb.get("final") and "court_xy" in fb["final"]]
            st.image(cv2.cvtColor(render_court_map(pts, px_per_m=38), cv2.COLOR_BGR2RGB), caption="Xanh = IN · Đỏ = OUT · Viền vàng = sát vạch")
            if fused:
                df = pd.DataFrame([{"t (s)": fb["t"], "kết quả": (fb.get("final") or {}).get("verdict", "?"),
                                    "sát vạch": (fb.get("final") or {}).get("close_call", False),
                                    "cách vạch (m)": (fb.get("final") or {}).get("signed_dist_m"),
                                    "nguồn": fb.get("source"), "cần xem lại": fb.get("needs_review", False)} for fb in fused])
                st.dataframe(df)
        with left:
            cam = st.selectbox("Camera", list(res["cams"]), key="rv_cam")
            r = res["cams"][cam]
            cal = path_of(cfg, "calibration") / f"{cam}.json"
            H = CourtHomography.load(cal) if cal.exists() else None
            ov = Overlay(r, H)
            evs = r["events"]
            fkey = f"fr_{cam}"
            st.session_state.setdefault(fkey, 0)

            def jump(cam=cam, evs=evs):
                i = st.session_state[f"ev_{cam}"]
                if i >= 0:
                    st.session_state[f"fr_{cam}"] = int(evs[i]["frame"])

            st.selectbox("Nhảy tới sự kiện", list(range(-1, len(evs))), key=f"ev_{cam}", on_change=jump,
                         format_func=lambda i: "—" if i < 0 else f"t={evs[i]['t']:.2f}s · {evs[i]['type']} {evs[i].get('verdict', '')}")
            n = max(1, r["meta"]["n_frames_processed"])
            f = st.slider("Frame (kéo / dùng phím ← → để tua từng khung)", 0, n - 1, key=fkey)
            cap = cv2.VideoCapture(r["meta"]["video"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, frame = cap.read()
            cap.release()
            if ok:
                st.image(cv2.cvtColor(ov.draw(frame, f), cv2.COLOR_BGR2RGB))
            else:
                st.warning(f"Không đọc được video: {r['meta']['video']}")
