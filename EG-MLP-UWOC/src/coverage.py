"""Does the synthetic EG training library represent the ten target records?

Checks (to be run later; nothing is fitted here):
 1. Parameter-space: every Table I EM estimate lies inside the prior support
    (synthetic.prior_coverage_of_paper).
 2. Summary-statistic ranges: target SI, skewness, kurtosis vs synthetic quantiles.
 3. Feature-space distance: for each target condition, distance from its
    standardised feature vector (estimation block) to the nearest synthetic
    TRAINING record, compared with the distribution of nearest-neighbour
    distances among synthetic VALIDATION records (percentile reported). A target
    beyond the ~99th percentile is flagged as out-of-distribution.
 4. Model mismatch: the target data are not EG-generated. Even inside the prior,
    an EG fit may be imperfect; this is assessed by the evaluation metrics, not here.

Only the estimation (train) blocks of the targets are used.

Usage (later):  python -m src.coverage --config configs/default.toml
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .config import load_config, output_dir, write_run_record
from .data_loader import load_all_conditions
from .preprocess import StandardScaler, extract_features, summary_statistics
from .synthetic import prior_coverage_of_paper
from .train_mlp import load_synthetic


def nn_distances(a: np.ndarray, b: np.ndarray, chunk: int = 128) -> np.ndarray:
    out = []
    bb = (b ** 2).sum(1)
    for i in range(0, len(a), chunk):
        ai = a[i:i + chunk]
        d2 = (ai ** 2).sum(1)[:, None] + bb[None, :] - 2 * ai @ b.T
        out.append(np.sqrt(np.maximum(d2.min(1), 0)))
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.toml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fcfg = cfg["features"]
    syn = load_synthetic(cfg)
    conds = load_all_conditions(cfg)
    est_split = cfg["estimation"]["estimate_from_split"]
    out = output_dir(cfg, "coverage")
    report = {"prior_contains_paper_estimates": prior_coverage_of_paper(cfg["synthetic"]["prior"])}

    rows = []
    for rep in fcfg["representations"]:
        xtr = syn["train"][f"X_{rep}"]
        sc = StandardScaler.fit(xtr)
        tr = sc.transform(xtr)
        va = sc.transform(syn["validation"][f"X_{rep}"])
        ref = nn_distances(va, tr)
        for c in conds:
            t = sc.transform(extract_features(c.block(est_split), rep, fcfg))
            d = float(nn_distances(t, tr)[0])
            rows.append({"representation": rep, "water": c.water, "bubble_level": c.bubble_level,
                         "nn_distance": d, "percentile_vs_synthetic_val": float((ref < d).mean() * 100),
                         "flag_out_of_distribution": bool(d > np.quantile(ref, 0.99))})
    pd.DataFrame(rows).to_csv(out / "feature_space_coverage.csv", index=False)

    # Summary-statistic ranges (stats computed on the raw scale for readability)
    names = ("skewness", "kurtosis", "scintillation_index")
    tgt = []
    for c in conds:
        s = summary_statistics(c.block(est_split), names, log_scale_stats=False)
        tgt.append({"water": c.water, "bubble_level": c.bubble_level, **dict(zip(names, s))})
    pd.DataFrame(tgt).to_csv(out / "target_summary_statistics.csv", index=False)
    theta = syn["train"]["theta"]
    si = 2 * theta[:, 0] * theta[:, 1] ** 2 + (1 - theta[:, 0]) * theta[:, 2] * theta[:, 3] ** 2 * (1 + theta[:, 2]) - 1
    report["synthetic_train_SI_quantiles"] = dict(zip(["q0.1%", "q1%", "q50%", "q99%", "q99.9%"],
                                                      np.quantile(si, [.001, .01, .5, .99, .999]).tolist()))
    (out / "coverage_report.json").write_text(json.dumps(report, indent=2))
    write_run_record(cfg, out, "coverage")
    print(f"[coverage] written to {out}")


if __name__ == "__main__":
    main()
