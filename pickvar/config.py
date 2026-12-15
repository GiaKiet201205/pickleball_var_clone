"""Đọc cấu hình & đường dẫn dự án."""
from __future__ import annotations
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "project.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get('analyze', {}).get('aicheckvar', {}).get('fallback'):
        from .aicheckvar import select_weights
        select_weights(cfg)
    return cfg


def path_of(cfg: dict, key: str) -> Path:
    return ROOT / cfg["paths"][key]


def cams_of(cfg: dict) -> list[str]:
    return list(cfg["cameras"].keys())


def ensure_dirs(cfg: dict) -> None:
    for key in cfg["paths"]:
        base = path_of(cfg, key)
        base.mkdir(parents=True, exist_ok=True)
        if key in ("videos", "frames", "prelabels", "labels"):
            for cam in cams_of(cfg):
                (base / cam).mkdir(parents=True, exist_ok=True)


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
