"""Evaluate every available estimate (MLP-A, MLP-B, EM) with identical metrics and data.

Split mode (default, fair comparison):
  theta estimated from the estimation block (train) by every method,
  metrics computed on [evaluation].eval_split (test) of the same condition.
Full mode (paper-style, in-sample, labelled as such):
  theta estimated from the full record and metrics computed on the full record.

Inputs : outputs/amortized/estimates_<mode>/estimates.csv
         outputs/selfsup/<mode>/estimates.csv
         outputs/em/<mode>/estimates.csv
Outputs: outputs/evaluation/<mode>/metrics_long.csv     (one row per estimate)
         outputs/evaluation/<mode>/seed_stability.csv   (mean/std over seeds)
Missing estimate files are reported and skipped, never silently replaced.

Usage (later):  python -m src.evaluate --config configs/default.toml [--mode split|full]
"""

from __future__ import annotations

import argparse

import pandas as pd

from .config import load_config, output_dir, write_run_record
from .data_loader import load_all_conditions
from .metrics import evaluate_estimate

PARAMS = ["w", "lambda", "alpha", "beta"]


def estimate_files(cfg: dict, mode: str) -> dict:
    return {"MLP-A": output_dir(cfg, "amortized", f"estimates_{mode}") / "estimates.csv",
            "MLP-B": output_dir(cfg, "selfsup", mode) / "estimates.csv",
            "EM": output_dir(cfg, "em", mode) / "estimates.csv"}


def load_estimates(cfg: dict, mode: str) -> pd.DataFrame:
    frames = []
    for name, path in estimate_files(cfg, mode).items():
        if path.exists():
            df = pd.read_csv(path, dtype={"bubble_level": str})
            df["method_key"] = name
            frames.append(df)
        else:
            print(f"[evaluate] NOTE: {name} estimates not found at {path} - skipped")
    if not frames:
        raise FileNotFoundError("no estimate files found; run the estimation stages first")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--mode", choices=["split", "full"], default="split")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ecfg = cfg["evaluation"]
    eval_split = "full" if args.mode == "full" else ecfg["eval_split"]
    if args.mode == "split" and eval_split == cfg["estimation"]["estimate_from_split"]:
        raise ValueError("eval_split equals estimate_from_split: not a held-out evaluation")
    est = load_estimates(cfg, args.mode)
    conds = {(c.water, c.bubble_level): c for c in load_all_conditions(cfg)}
    rows = []
    for rd in est.to_dict("records"):     # dict rows: "lambda" is a Python keyword
        c = conds[(rd["water"], rd["bubble_level"])]
        theta = [float(rd[p]) for p in PARAMS]
        m = evaluate_estimate(c.block(eval_split), theta, ecfg)
        rows.append({**{k: rd.get(k) for k in ("method_key", "method", "variant", "selected_variant",
                                                 "point_estimate_seed", "seed", "water", "bubble_level")},
                     **dict(zip(PARAMS, theta)), "eval_split": eval_split, **m})
    out = output_dir(cfg, "evaluation", args.mode)
    long = pd.DataFrame(rows)
    long.to_csv(out / "metrics_long.csv", index=False)

    # Seed stability (MLP-A selected variant and MLP-B): mean and std over seeds.
    keep = long[(long.method_key != "MLP-A") | (long.selected_variant == True)]   # noqa: E712
    cols = PARAMS + ["mse_eq16", "r2_eq17", "si_model_eq4", "extra_mean_nll"]
    stab = keep.groupby(["method_key", "water", "bubble_level"])[cols].agg(["mean", "std", "count"])
    stab.to_csv(out / "seed_stability.csv")
    n_invalid = int((~long["constraints_ok"]).sum()) if "constraints_ok" in long else 0
    write_run_record(cfg, out, f"evaluate_{args.mode}", {"invalid_estimates": n_invalid})
    print(f"[evaluate] {len(long)} rows -> {out / 'metrics_long.csv'}; invalid estimates: {n_invalid}")


if __name__ == "__main__":
    main()
