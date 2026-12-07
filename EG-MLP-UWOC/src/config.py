"""Configuration loading, path resolution, seeding and reproducibility records."""

from __future__ import annotations

import hashlib
import json
import platform
import random
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "configs/default.toml") -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with p.open("rb") as fh:
        cfg = tomllib.load(fh)
    cfg["_config_path"] = str(p)
    return cfg


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def output_dir(cfg: dict, *parts: str) -> Path:
    d = resolve(cfg["project"]["output_root"]).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def torch_dtype(cfg: dict):
    import torch
    return {"float64": torch.float64, "float32": torch.float32}[cfg["project"]["dtype"]]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_info() -> dict:
    info = {"python": sys.version, "platform": platform.platform(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(), "numpy": np.__version__}
    for mod in ("scipy", "torch", "pandas", "matplotlib"):
        try:
            info[mod] = __import__(mod).__version__
        except ImportError:
            info[mod] = None
    return info


def write_run_record(cfg: dict, out: Path, stage: str, extra: dict | None = None) -> None:
    """Save the full config + environment next to every stage's outputs."""
    record = {"stage": stage, "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
              "config_path": cfg.get("_config_path"), "environment": environment_info()}
    if extra:
        record.update(extra)
    (out / f"run_record_{stage}.json").write_text(json.dumps(record, indent=2, default=str))
