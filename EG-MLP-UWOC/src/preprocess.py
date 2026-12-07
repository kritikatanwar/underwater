"""Feature extraction and train-only standardisation.

Exactly the same functions are applied to synthetic EG records (training the
amortised MLP) and to the target channel blocks (inference), so the input
representation is consistent between training and inference.

Representations
---------------
histogram            : bin probabilities on fixed piecewise edges (+ underflow / overflow bins)
histogram_plus_stats : histogram + [mean, variance, std, skewness, kurtosis, SI]
quantiles_plus_stats : quantiles of ln(I) at 1%..99% + the same statistics
(The true EG parameters are never part of any feature vector.)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew


# ------------------------------- binning ------------------------------------ #
def histogram_edges(fcfg: dict) -> np.ndarray:
    lo, mid, hi = fcfg["hist_log_low"], fcfg["hist_lin_mid"], fcfg["hist_log_high"]
    if not (lo["stop"] == mid["start"] and mid["stop"] == hi["start"]):
        raise ValueError("histogram segments must be contiguous")
    e_lo = np.geomspace(lo["start"], lo["stop"], lo["bins"] + 1)
    e_mid = np.linspace(mid["start"], mid["stop"], mid["bins"] + 1)
    e_hi = np.geomspace(hi["start"], hi["stop"], hi["bins"] + 1)
    inner = np.concatenate([e_lo, e_mid[1:], e_hi[1:]])
    # Underflow [0, first) and overflow [last, inf) bins: every observation is counted.
    return np.concatenate([[0.0], inner, [np.inf]])


def histogram_probabilities(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges, x, side="right") - 1
    idx = np.clip(idx, 0, len(edges) - 2)
    counts = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    return counts / x.size


# ------------------------------- statistics --------------------------------- #
STAT_NAMES = ("mean", "variance", "std", "skewness", "kurtosis", "scintillation_index")


def summary_statistics(x: np.ndarray, names=STAT_NAMES, log_scale_stats: bool = True) -> np.ndarray:
    m, v = float(np.mean(x)), float(np.var(x))
    vals = {"mean": m, "variance": v, "std": np.sqrt(v),
            "skewness": float(skew(x)), "kurtosis": float(kurtosis(x, fisher=True)),
            "scintillation_index": v / m**2}
    if log_scale_stats:
        tiny = 1e-300
        for k in ("variance", "std", "scintillation_index"):
            vals[k] = float(np.log(max(vals[k], tiny)))
    out = np.array([vals[n] for n in names], dtype=float)
    out[~np.isfinite(out)] = 0.0
    return out


def log_quantiles(x: np.ndarray, n_levels: int) -> np.ndarray:
    p = np.arange(1, n_levels + 1) / (n_levels + 1)
    return np.quantile(np.log(x), p)


# ------------------------------- features ----------------------------------- #
def validate_intensities(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).ravel()
    if x.size < 2 or not np.all(np.isfinite(x)) or np.any(x <= 0):
        raise ValueError("intensities must be a finite, strictly positive 1-D array with >= 2 values")
    return x


def extract_features(x: np.ndarray, representation: str, fcfg: dict,
                     edges: np.ndarray | None = None) -> np.ndarray:
    x = validate_intensities(x)
    edges = histogram_edges(fcfg) if edges is None else edges
    stats = lambda: summary_statistics(x, tuple(fcfg["stats"]), fcfg["log_transform_scale_stats"])
    if representation in ("histogram", "histogram_plus_stats"):
        h = histogram_probabilities(x, edges)
        if fcfg["histogram_transform"] == "sqrt":
            h = np.sqrt(h)
        return h if representation == "histogram" else np.concatenate([h, stats()])
    if representation == "quantiles_plus_stats":
        return np.concatenate([log_quantiles(x, fcfg["quantile_levels"]), stats()])
    raise ValueError(f"unknown representation {representation!r}")


def feature_dim(representation: str, fcfg: dict) -> int:
    n_hist = len(histogram_edges(fcfg)) - 1
    n_stats = len(fcfg["stats"])
    return {"histogram": n_hist, "histogram_plus_stats": n_hist + n_stats,
            "quantiles_plus_stats": fcfg["quantile_levels"] + n_stats}[representation]


def extract_all_representations(x: np.ndarray, fcfg: dict, edges=None) -> dict[str, np.ndarray]:
    return {r: extract_features(x, r, fcfg, edges) for r in fcfg["representations"]}


# ------------------------------- scaler ------------------------------------- #
@dataclass
class StandardScaler:
    """Feature standardiser fitted on TRAINING features only."""
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x_train: np.ndarray, min_std: float = 1e-8) -> "StandardScaler":
        mu = x_train.mean(axis=0)
        sd = x_train.std(axis=0)
        sd = np.where(sd < min_std, 1.0, sd)      # constant features pass through centred
        return cls(mu, sd)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(x) - self.mean) / self.std

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "StandardScaler":
        return cls(np.asarray(d["mean"]), np.asarray(d["std"]))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: Path) -> "StandardScaler":
        return cls.from_dict(json.loads(path.read_text()))
