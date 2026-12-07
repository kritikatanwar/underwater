"""Loading the ten (water type x bubble level) channel records and splitting them.

The records are SIMULATED (synthetic Monte-Carlo bubble-obstruction data
calibrated to the paper's measured scintillation indices), not raw experimental
measurements. Each condition keeps its own identity throughout the pipeline;
freshwater and salty-water samples are never pooled.

Split: contiguous time blocks (train | validation | test) inside each record.
Contiguous blocks avoid any interleaving of neighbouring samples between splits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import resolve, sha256


@dataclass
class ChannelCondition:
    water: str                     # "salty" | "fresh"
    bubble_level: str              # "0.0", "2.4", ... (L/min) - original file label
    file: str
    raw: np.ndarray                # original I column (as stored)
    splits: dict[str, np.ndarray] = field(default_factory=dict)   # normalised blocks
    normalization_mean: float = 1.0
    sha256: str = ""

    @property
    def key(self) -> str:
        return f"{self.water}_BL{self.bubble_level}"

    @property
    def label(self) -> str:
        return f"{'Salty' if self.water == 'salty' else 'Fresh'} water, BL = {float(self.bubble_level):g} L/min"

    def block(self, split: str) -> np.ndarray:
        """split in {"train","validation","test","full"} (normalised intensities)."""
        return self.splits[split]


def split_bounds(n: int, cfg_split: dict) -> dict[str, tuple[int, int]]:
    f_tr, f_va, f_te = (cfg_split[k] for k in ("train_fraction", "validation_fraction", "test_fraction"))
    if abs(f_tr + f_va + f_te - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1")
    a, b = int(round(f_tr * n)), int(round((f_tr + f_va) * n))
    return {"train": (0, a), "validation": (a, b), "test": (b, n)}


def load_condition(cfg: dict, water: str, bl: str) -> ChannelCondition:
    dcfg = cfg["data"]
    fname = dcfg["file_pattern"].format(water=water, bl=bl)
    path = resolve(dcfg["raw_dir"]) / fname
    df = pd.read_csv(path)
    col = dcfg["intensity_column"]
    if col not in df.columns:
        raise KeyError(f"{fname}: column {col!r} not found; columns = {list(df.columns)}")
    raw = df[col].to_numpy(dtype=float)
    if not np.all(np.isfinite(raw)) or np.any(raw <= 0):
        bad = int(np.sum(~np.isfinite(raw) | (raw <= 0)))
        raise ValueError(f"{fname}: {bad} non-finite or non-positive intensities; the EG "
                         "support is I > 0 - handle explicitly before fitting.")
    bounds = split_bounds(len(raw), cfg["split"])
    cond = ChannelCondition(water=water, bubble_level=bl, file=fname, raw=raw, sha256=sha256(path))
    if dcfg["normalize_by_mean"]:
        s0, s1 = bounds[dcfg["normalization_stat_split"]] if dcfg["normalization_stat_split"] != "full" \
            else (0, len(raw))
        cond.normalization_mean = float(raw[s0:s1].mean())
    x = raw / cond.normalization_mean
    cond.splits = {k: x[s0:s1] for k, (s0, s1) in bounds.items()}
    cond.splits["full"] = x
    return cond


def load_all_conditions(cfg: dict) -> list[ChannelCondition]:
    """All ten conditions in Table I order (salty 0..16.5, then fresh 0..16.5)."""
    return [load_condition(cfg, w, bl) for w in cfg["data"]["water_types"]
            for bl in cfg["data"]["bubble_levels"]]


def load_manifest(cfg: dict) -> dict:
    p = resolve(cfg["data"]["manifest"])
    return json.loads(p.read_text()) if p.exists() else {}


def condition_keys(cfg: dict) -> list[tuple[str, str]]:
    return [(w, bl) for w in cfg["data"]["water_types"] for bl in cfg["data"]["bubble_levels"]]
