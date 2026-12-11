"""Replay cached ball observations and review every labeled bounce without YOLO."""
from __future__ import annotations

import argparse
from collections import Counter
import html
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .bounce_evaluation import evaluate, read_labels
from .ground_contact import ball_shadow
from .video_bounce import collect_contacts

STAGES = ["segment_or_scene", "frame_gap", "timestamps_or_span", "nonfinite_coordinates",
          "model_anchors", "fit_support", "adaptive_support", "low_speed", "side_impulse", "overhead_shape",
          "intersection_outside_gap", "fit_residual", "smooth_flight", "accepted"]
EXPLANATIONS = {
    "insufficient_points": "Chưa đủ 3 detection thật cho mỗi chân gần điểm chạm.",
    "segment_or_scene": "Cửa sổ đi qua đoạn tracking, cảnh hoặc geometry khác.",
    "frame_gap": "Khoảng hụt detection vượt giới hạn frame.",
    "timestamps_or_span": "Khoảng thời gian hoặc tổng chiều dài cửa sổ vượt giới hạn.",
    "fit_support": "Một chân không đủ 3 điểm đồng thuận với đường fit.",
    "adaptive_support": "Cửa sổ thu ngắn không đủ 7 điểm đo đồng thuận.",
    "model_anchors": "Nguồn đo ảnh chuyển động chưa có đủ neo YOLO để xác nhận đối tượng bóng.",
    "low_speed": "Vận tốc fit thấp hơn ngưỡng.",
    "side_impulse": "Đổi vận tốc không thỏa luật ứng viên bounce Side.",
    "intersection_outside_gap": "Giao điểm hai chân nằm ngoài khoảng quan sát kẹp điểm chạm.",
    "fit_residual": "Hai chân không gặp nhau đủ gần hoặc sai số fit quá lớn.",
    "smooth_flight": "Quỹ đạo cong trơn giải thích dữ liệu gần bằng hoặc tốt hơn một xung.",
    "accepted": "Có ứng viên fit; cần xem bước chọn sự kiện/hình học hoặc sai lệch thời điểm.",
    "no_bracketing_window": "Không có cửa sổ đủ điểm kẹp nhãn trong ±2 frame.",
}


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _predictions(result):
    return [dict(video=result["video"], frame=e["frame_exact"]) for e in result["contacts"]]


def _matched_frames(metrics, video):
    return {int(m["label_frame"]) for m in metrics["per_video"][video]["matches"]}


def audit_support(result, labels, traces, baseline_metrics, updated_metrics):
    """Report nearby, full-track fit attempts, never refit a label-cropped track.

    A selected gate is the furthest gate reached among bracketing attempts;
    this is an explanation of candidate rejection, not a causal ground truth.
    """
    video, fps = result["video"], result["fps"]
    original = _matched_frames(baseline_metrics, video)
    updated = _matched_frames(updated_metrics, video)
    points = result["ball"]
    records = []
    for label in labels:
        if label["video"] != video or label["type"] != "bounce":
            continue
        f = label["frame"]
        nearby = [p for p in points if abs(p["f"]-f) <= max(12, round(.4*fps))]
        attempts = [t for t in traces if not t["overhead"] and t["bracket_frames"][0]-2 <= f <= t["bracket_frames"][1]+2]
        best = max(attempts, key=lambda t: STAGES.index(t["reason"]), default=None)
        before = [p for p in nearby if p["f"] < f]
        after = [p for p in nearby if p["f"] > f]
        center = any(p["f"] == f for p in nearby)
        enough = ((len(before) >= 3 and len(after)+center >= 3) or
                  (len(before)+center >= 3 and len(after) >= 3))
        reason = ("insufficient_points" if not enough else best["reason"] if best else "no_bracketing_window")
        coordinate = ([float(label["x"]), float(label["y"])]
                      if label["x"] != "" and label["y"] != "" else None)
        near = [p for p in nearby if abs(p["f"]-f) <= 2]
        distance = min((math.dist(coordinate, [p["x"], p["y"]]) for p in near), default=None) if coordinate else None
        records.append(dict(frame=f, time_estimate_s=f/fps, label_xy=coordinate,
                            baseline_match=f in original, updated_match=f in updated,
                            reason=reason, explanation=EXPLANATIONS.get(reason, reason),
                            points_before=len(before), points_after=len(after), point_at_label=center,
                            nearby_points=nearby, attempts=attempts, best_attempt=best,
                            rejection_counts=dict(Counter(t["reason"] for t in attempts)),
                            min_distance_within_2_frames_px=distance))
    return records


def _render_record(record, image, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = record["nearby_points"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    # Separate groups visually; never draw a flight across a segment boundary.
    groups = {}
    for p in points:
        groups.setdefault((p.get("scene"), p.get("seg"), p.get("geometry_epoch")), []).append(p)
    for group in groups.values():
        axes[0].plot([p["x"] for p in group], [p["y"] for p in group], ".-", linewidth=1)
        axes[1].plot([p["f"] for p in group], [p["y"] for p in group], ".-", linewidth=1)
    image_points = [p for p in points if p.get("state") == "image_det"]
    if image_points:
        axes[0].scatter([p["x"] for p in image_points], [p["y"] for p in image_points], c="orange", s=16)
        axes[1].scatter([p["f"] for p in image_points], [p["y"] for p in image_points], c="orange", s=16,
                        label="Measured image support")
    if record["label_xy"]:
        x, y = record["label_xy"]
        axes[0].scatter([x], [y], marker="+", s=150, c="lime", linewidths=2, label="Manual label")
        axes[1].scatter([record["frame"]], [y], marker="+", s=100, c="green", label="Manual label")
    axes[0].set_title(f"Decoded frame {record['frame']} / measured trajectory")
    axes[0].set_xlim(0, image.shape[1]); axes[0].set_ylim(image.shape[0], 0)
    axes[1].axvline(record["frame"], color="gray", linestyle="--")
    axes[1].invert_yaxis(); axes[1].set_xlabel("Original frame index"); axes[1].set_ylabel("Image y (pixels, down)")
    axes[1].set_title(record["reason"])
    best = record["best_attempt"]
    if best:
        lo, hi = best["bracket_frames"]
        axes[1].axvspan(lo, hi, color="orange", alpha=.15, label="Fit bracket")
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(loc="best")
    fig.savefig(output, dpi=120)
    plt.close(fig)


def run_audit(result_path, labels_path, output, render=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    labels = read_labels(labels_path)
    if {row["video"] for row in labels} != {result["video"]}:
        raise ValueError("Audit expects labels for exactly the cached result's video")
    settings = result.get("bounce_settings", {})
    snapshots = {int(k): value for k, value in result["court_projections"].items()}
    measured = {p["f"]: p for p in result["ball"] if p["state"] == "det"}
    shadows = {}
    # Decode from zero to keep VFR indices exact. Recheck shadows without YOLO.
    cap = cv2.VideoCapture(result["video"])
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open source video: {result['video']}")
        for f in range(result["frames"]):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Source video ended before cached frame {f}")
            if f in measured:
                p = measured[f]
                shadows[f] = ball_shadow(image, [p["x"], p["y"]])
    finally:
        cap.release()
    replayed = {}
    metrics = {}
    traces = {}
    for name, adaptive in (("baseline", bool(settings.get("adaptive_windows", False))), ("updated", True)):
        diagnostics, trace = {}, []
        events = collect_contacts(result["ball"], shadows, snapshots, result["fps"],
                                  image_width=result["image_size"][0],
                                  max_missing=settings.get("max_missing_frames", 4),
                                  leg_points=settings.get("leg_points", 4),
                                  adaptive_windows=adaptive, diagnostics=diagnostics, trace=trace)
        candidate = dict(result, contacts=events, bounce_diagnostics=dict(diagnostics, selected_contacts=len(events)),
                         bounce_settings=dict(settings, adaptive_windows=adaptive),
                         replay_source=str(result_path))
        replayed[name], traces[name] = candidate, trace
        metrics[name] = evaluate(labels, _predictions(candidate))
        _write_json(output/f"result_{name}.json", candidate)
        _write_json(output/f"metrics_{name}.json", metrics[name])
        _write_json(output/f"fit_trace_{name}.json", trace)
    # Catch a changed source/decoder/config before presenting a misleading comparison.
    original_frames = [e["frame_exact"] for e in result["contacts"]]
    baseline_frames = [e["frame_exact"] for e in replayed["baseline"]["contacts"]]
    baseline_reproduced = len(original_frames) == len(baseline_frames) and np.allclose(original_frames, baseline_frames, atol=1e-6, rtol=0)
    records = audit_support(result, labels, traces["baseline"], metrics["baseline"], metrics["updated"])
    missed = [record for record in records if not record["baseline_match"]]
    comparison = dict(source_result=str(result_path), labels=str(labels_path),
                      baseline_reproduced=bool(baseline_reproduced), baseline=metrics["baseline"], updated=metrics["updated"],
                      recovered_frames=[r["frame"] for r in records if not r["baseline_match"] and r["updated_match"]],
                      lost_frames=[r["frame"] for r in records if r["baseline_match"] and not r["updated_match"]],
                      baseline_miss_reasons=dict(Counter(r["reason"] for r in missed)),
                      validation_scope="Development clip used for diagnosis; no independent validation claim.",
                      records=records)
    _write_json(output/"audit.json", comparison)
    cards = []
    if render:
        import os
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/pickleball_bounce_matplotlib")
        images = output/"images"
        images.mkdir(exist_ok=True)
        targets = {r["frame"]: r for r in missed}
        cap = cv2.VideoCapture(result["video"])
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open source video: {result['video']}")
            for f in range(max(targets, default=-1)+1):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"Source video ended at {f}")
                if f in targets:
                    _render_record(targets[f], image, images/f"bounce_{f}.png")
        finally:
            cap.release()
    for record in missed:
        f = record["frame"]
        status = "ĐÃ TÌM LẠI" if record["updated_match"] else "CÒN BỎ SÓT"
        plot = f'<img src="images/bounce_{f}.png" alt="Frame and trajectory {f}">' if render else ""
        details = json.dumps(record["best_attempt"], indent=2, ensure_ascii=False)
        cards.append(f'<article><h2>Frame {f} — {status}</h2><p>{html.escape(record["explanation"])}</p>'
                     f'<p>Điểm trước/sau gần nhãn: {record["points_before"]}/{record["points_after"]} '
                     f'(đếm này chưa kiểm tra cùng đoạn/gap). Cổng của các cửa sổ kẹp nhãn: '
                     f'{html.escape(str(record["rejection_counts"]))}</p>{plot}'
                     f'<details><summary>Cửa sổ đi xa nhất qua chuỗi cổng</summary><pre>{html.escape(details)}</pre></details></article>')
    table = "".join(f'<tr><td>{name}</td><td>{m["tp"]}</td><td>{m["fp"]}</td><td>{m["fn"]}</td>'
                    f'<td>{100*m["precision"]:.2f}%</td><td>{100*m["recall"]:.2f}%</td><td>{100*m["f1"]:.2f}%</td></tr>'
                    for name, m in metrics.items())
    page = ('<!doctype html><html lang="vi"><meta charset="utf-8"><title>Bounce audit</title>'
            '<style>body{font:16px system-ui;max-width:1350px;margin:32px auto;padding:0 20px;background:#f6f7fa;color:#172033}'
            'article{background:white;padding:20px;margin:20px 0;border:1px solid #ddd;border-radius:10px}'
            'img{width:100%}table{border-collapse:collapse}td,th{padding:10px;border:1px solid #bbb}'
            'pre{overflow:auto;font-size:13px}</style><h1>Kiểm tra bounce bị bỏ sót</h1>'
            '<p>So sánh trên cùng detection, timestamps, geometry và bằng chứng bóng đổ. Không chạy lại YOLO. '
            'Đây là clip phát triển đã dùng để sửa code; chưa phải kiểm chứng tổng quát.</p>'
            f'<p>Baseline tái lập từ cache: {baseline_reproduced}. '
            'Lý do từng nhãn là cổng xa nhất đạt được trong các cửa sổ kẹp nhãn ±2 frame; '
            'không phải phân loại nguyên nhân vật lý độc lập.</p>'
            '<table><tr><th>Phiên bản</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th><th>F1</th></tr>'
            + table + '</table>' + ''.join(cards) + '</html>')
    (output/"index.html").write_text(page, encoding="utf-8")
    if not baseline_reproduced:
        raise ValueError("Baseline replay differs from cached contacts; inspect audit before trusting comparison")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--render", action="store_true", help="Render exact source frames and trajectory plots")
    args = parser.parse_args()
    comparison = run_audit(args.result, args.labels, args.output, args.render)
    for name in ("baseline", "updated"):
        m = comparison[name]
        print(f"{name}: TP={m['tp']} FP={m['fp']} FN={m['fn']} F1={m['f1']:.3f}")
    print(f"Report: {args.output}/index.html")


if __name__ == "__main__":
    main()
