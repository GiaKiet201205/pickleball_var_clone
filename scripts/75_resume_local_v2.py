#!/usr/bin/env python3
"""Resume the interrupted ball_1588_v2 Colab run on a local NVIDIA GPU.

Download the original MyDrive/pickvar_1588 directory (including videos, bundle,
review, review_v2 and runs). Use only checkpoints from your own training run.
Never modifies the downloaded labels or the original Colab checkpoints.
"""
import argparse
import contextlib
import hashlib
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def extract_bundle(bundle, work):
    with zipfile.ZipFile(bundle) as archive:
        for name in archive.namelist():
            require((work / name).resolve().is_relative_to(work.resolve()),
                    f"Đường dẫn ZIP không hợp lệ: {name}")
        archive.extractall(work)


def mining_signature(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def reconstruct(root, work, config, original_run):
    from pickvar.colab_training import build_dataset, extract_queue
    from pickvar.colab_training_v2 import (
        augment_reviewed_crops, corrected_replay, file_sha256, mine_new_frames,
        required_review,
    )

    bundle = root / "colab_1588_bundle.zip"
    require(bundle.is_file(), f"Thiếu {bundle}")
    work.mkdir(parents=True, exist_ok=True)
    extract_bundle(bundle, work)
    manifest = read_json(work / "manifest.json")
    baseline = work / "weights/start.pt"
    require(file_sha256(baseline) == manifest["weights_sha256"] == config["baseline_sha256"],
            "Bundle/model gốc khác cấu hình Colab V2.")
    prior = root / config["starting_weights"]
    require(prior.is_file() and file_sha256(prior) == config["weights_sha256"],
            "Thiếu hoặc sai best.pt V1 dùng làm checkpoint nguồn.")

    old_rows = extract_queue(root / "videos", work / "new_images", manifest, per_video=150)
    old_labels = root / "review/labels"
    new_labels = root / "review_v2/labels"
    val_labels = root / "review_v2/validation_labels"
    required_review(old_rows, old_labels, "nhãn cũ")

    # Use the already selected Colab plan. Never re-mine or substitute proposals.
    mining_id = config["mining_id"]
    plan = root / "review_v2/mining" / mining_id
    settings = read_json(plan / "settings.json")
    expected_settings = dict(
        version=2, weights_sha256=config["baseline_sha256"],
        roi=config["far_roi"], poster_y=settings["poster_y"],
        scan_per_video=settings["scan_per_video"],
        new_per_video=settings["new_per_video"],
        videos=manifest["videos"], old_ids=[r["id"] for r in old_rows],
    )
    require(settings == expected_settings and mining_signature(settings) == mining_id,
            "Mining plan không khớp dataset đã train trên Colab.")
    for video in manifest["videos"]:
        name = Path(video["name"]).stem
        entries = read_json(plan / (name + ".json"))
        require(bool(entries), f"Thiếu danh sách frame đã chọn cho {name}")
        for entry in entries:
            label = new_labels / f'{name}_{entry["frame"]:06d}.txt'
            require(label.is_file(), f"Thiếu nhãn đã duyệt: {label}")
    local_review = work / "review_cache"
    shutil.copytree(plan, local_review / "mining" / mining_id, dirs_exist_ok=True)
    new_rows, actual_mining_id = mine_new_frames(
        root / "videos", work / "mined_images", manifest, old_rows, baseline,
        local_review, tuple(config["far_roi"]), settings["poster_y"],
        settings["scan_per_video"], settings["new_per_video"],
    )
    require(actual_mining_id == mining_id, "Mining ID khác run gốc.")
    required_review(new_rows, new_labels, "ảnh mới")

    replay = work / "replay"
    val_rows = [
        dict(id=im.stem, image=str(im), video="validation", group="validation")
        for im in sorted((replay / "images/val").glob("*.jpg"))
    ]
    require(bool(val_rows), "Bundle thiếu validation.")
    required_review(val_rows, val_labels, "validation")

    stage = work / "v2_label_stage"
    stage.mkdir(parents=True, exist_ok=True)
    for group, labels in [(old_rows, old_labels), (new_rows, new_labels)]:
        for row in group:
            name = row["id"] + ".txt"
            shutil.copy2(labels / name, stage / name)
    full = old_rows + new_rows
    require(len({r["id"] for r in full}) == len(full), "Trùng mã frame.")
    crops = augment_reviewed_crops(
        full, stage, work / "far_crops", tuple(config["far_roi"]),
        config["max_far_positive"], config["max_far_negative"],
    )
    corrected = corrected_replay(replay, work / "v2_corrected_replay", val_rows, val_labels)
    with contextlib.redirect_stdout(io.StringIO()):
        data = build_dataset(full + crops, stage, corrected, work / "datasets", min_per_video=150)
    info = read_json(data.parent / "review_manifest.json")
    require(info["fingerprint"] == config["dataset_fingerprint"],
            "Fingerprint khác Colab. Không resume. Kiểm tra video/nhãn/mining plan.")
    require(info == read_json(original_run / "data_manifest.json"),
            "Manifest dataset khác run đã lưu trên Colab.")
    print(f"Dataset: {data}", flush=True)
    print(f"Fingerprint khớp: {info['fingerprint']}", flush=True)
    return data


def verify_checkpoint(ckpt, config, expected_batch=None):
    args = ckpt.get("train_args")
    require(isinstance(args, dict), "Checkpoint thiếu train_args.")
    epoch = ckpt.get("epoch", -1)
    require(isinstance(epoch, int) and 0 <= epoch < config["epochs"] - 1,
            "Checkpoint đã hoàn thành hoặc không còn epoch để resume.")
    require(ckpt.get("optimizer") is not None,
            "last.pt đã bị strip optimizer; không thể resume chính xác.")
    for key in ("epochs", "imgsz"):
        require(args.get(key) == config[key], f"Checkpoint khác cấu hình {key}.")
    require(args.get("batch") == (config["batch"] if expected_batch is None else expected_batch),
            "Checkpoint khác batch đã lưu.")
    require(Path(str(args.get("data", ""))).parent.name == config["dataset_fingerprint"][:16],
            "Checkpoint không trỏ tới dataset V2 đã lưu.")
    return epoch


def train_local(root, work, original_run, config, data, batch):
    import torch
    import ultralytics
    from ultralytics import YOLO
    from pickvar.colab_training_v2 import atomic_json, atomic_copy

    require(ultralytics.__version__ == config["ultralytics"],
            f"Cài đúng ultralytics=={config['ultralytics']} trước khi resume.")
    require(torch.cuda.is_available(),
            "PyTorch không thấy CUDA. Kiểm tra nvidia-smi và bản PyTorch có CUDA.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2), flush=True)

    # Preserve Colab artifacts; local checkpoints live in a separate run.
    out = root / "local_runs/ball_1588_v2"
    marker = out / "resume_config.json"
    status = out / "status.json"
    local_config = dict(config, local_batch=batch)
    local_last = out / "weights/last.pt"
    if marker.exists():
        saved = read_json(marker)
        saved_batch = saved.get("local_batch", config["batch"])
        require({k: v for k, v in saved.items() if k != "local_batch"} == config,
                "Thư mục resume local chứa cấu hình khác.")
        require(saved_batch == batch or not local_last.is_file(),
                f"Run local đã có checkpoint batch={saved_batch}. Giữ --batch {saved_batch}.")
        if status.exists() and read_json(status).get("completed"):
            print(f"Run local đã hoàn thành: {out / 'weights/best.pt'}")
            return
    else:
        require(not out.exists() or not any(out.iterdir()), f"Thư mục local đã có dữ liệu: {out}")
        out.mkdir(parents=True, exist_ok=True)
    atomic_json(marker, local_config)

    weights = out / "weights"
    local_last = weights / "last.pt"
    source = local_last if local_last.is_file() else original_run / "last.pt"
    # Only use checkpoints from your own trusted training. Loading a PT file
    # requires Python pickle for Ultralytics model and optimizer objects.
    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    epoch = verify_checkpoint(ckpt, config, batch if source == local_last else config["batch"])

    if source != local_last:
        atomic_copy(original_run / "best.pt", weights / "best.pt")
        if (original_run / "results.csv").is_file():
            atomic_copy(original_run / "results.csv", out / "results.csv")
    else:
        require((weights / "best.pt").is_file(), "Run local thiếu best.pt.")

    # Colab paths do not exist locally. Change only filesystem locations on a
    # separate resume copy; preserve learned weights and optimizer state.
    # A smaller physical batch is permitted by Ultralytics resume for low VRAM.
    ckpt["train_args"] = dict(
        ckpt["train_args"], data=str(data), project=str(out.parent),
        name=out.name, save_dir=str(out), exist_ok=True, device=0, batch=batch,
    )
    relocated = work / "resume_local_input.pt"
    temp = relocated.with_suffix(".tmp")
    torch.save(ckpt, temp)
    temp.replace(relocated)
    del ckpt

    model = YOLO(str(relocated))
    require(model.ckpt is not None and model.ckpt.get("optimizer") is not None,
            "Ultralytics không nhận checkpoint còn optimizer.")

    def check_start(trainer):
        require(Path(trainer.save_dir).resolve() == out.resolve(),
                f"Ultralytics chọn sai thư mục output: {trainer.save_dir}")
        require(trainer.start_epoch == epoch + 1,
                f"Ultralytics không resume từ epoch mong đợi: {trainer.start_epoch}")
        require(trainer.args.batch == batch, f"Ultralytics không dùng batch={batch}.")
        print(f"Tiếp tục từ epoch {epoch + 2}/{config['epochs']} · batch={batch}", flush=True)

    model.add_callback("on_train_start", check_start)
    atomic_json(status, dict(completed=False))
    model.train(resume=True, device=0, data=str(data), batch=batch)
    require((weights / "best.pt").is_file(), "Không tìm thấy best.pt sau train.")
    atomic_json(status, dict(completed=True))
    print(f"Hoàn thành. Ứng viên local: {weights / 'best.pt'}", flush=True)
    print("Chưa thay model đang dùng trong app; cần đánh giá trước.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True,
                   help="Thư mục pickvar_1588 đã tải về từ Drive.")
    p.add_argument("--prepare-only", action="store_true",
                   help="Chỉ tái tạo dataset và kiểm tra fingerprint, chưa train.")
    p.add_argument("--batch", type=int, choices=(1, 2), default=None,
                   help="Batch local. Chọn 1 cho GPU 6GB; giữ imgsz gốc.")
    args = p.parse_args()
    root = args.root.expanduser().resolve()
    original_run = root / "runs/ball_1588_v2"
    config = read_json(original_run / "training_config.json")
    require(config.get("version") == 2, "Đây không phải run Colab V2.")
    require(not read_json(original_run / "status.json").get("completed"),
            "Run Colab đã hoàn thành; không resume tiếp.")
    for name in ("last.pt", "best.pt", "data_manifest.json"):
        require((original_run / name).is_file(), f"Thiếu {original_run / name}")
    batch = config["batch"] if args.batch is None else args.batch
    require(1 <= batch <= config["batch"], "Batch local không được lớn hơn batch Colab.")
    print(f"Ultralytics yêu cầu: {config['ultralytics']}", flush=True)
    print(f"Batch Colab: {config['batch']} → batch local: {batch}; imgsz={config['imgsz']}", flush=True)

    # Catch missing package/GPU early, before re-decoding the long videos.
    import ultralytics
    require(ultralytics.__version__ == config["ultralytics"],
            f"Cài đúng ultralytics=={config['ultralytics']} trước.")
    if not args.prepare_only:
        import torch
        require(torch.cuda.is_available(),
                "Máy chưa có CUDA khả dụng. Kiểm tra nvidia-smi; không tự train CPU.")
    work = root / "local_work_v2"
    data = reconstruct(root, work, config, original_run)
    if args.prepare_only:
        print("Dataset khớp. Chạy lại lệnh bỏ --prepare-only để train.", flush=True)
    else:
        train_local(root, work, original_run, config, data, batch)


if __name__ == "__main__":
    main()
