"""Approach A inference: EG parameter estimates for each of the ten channel conditions.

For every trained amortised variant and seed, the condition's estimation block
(split mode: [estimation].estimate_from_split, default the train block; full mode:
the whole record) is converted to features and passed once through the MLP.
No target data were used to train these networks.

Usage (later):  python -m src.estimate_parameters --config configs/default.toml [--mode split|full]
"""

from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from .config import load_config, output_dir, torch_dtype, write_run_record
from .data_loader import load_all_conditions
from .mlp_model import load_checkpoint, predict_theta_np
from .preprocess import extract_features


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--mode", choices=["split", "full"], default="split")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dtype = torch_dtype(cfg)
    root = output_dir(cfg, "amortized")
    sel = json.loads((root / "selection.json").read_text())
    split = "full" if args.mode == "full" else cfg["estimation"]["estimate_from_split"]
    conditions = load_all_conditions(cfg)
    rows = []
    for variant in sel["scores"]:
        for seed in sel["all_seeds"]:
            ck = root / variant / f"seed{seed}"
            model, scaler = load_checkpoint(ck, dtype)
            rep = model.config.representation
            for cond in conditions:
                t0 = time.perf_counter()
                f = extract_features(cond.block(split), rep, cfg["features"])
                t1 = time.perf_counter()
                theta, z = predict_theta_np(model, scaler, f[None, :], dtype)
                t2 = time.perf_counter()
                rows.append({"method": "MLP-A (amortised)", "mode": args.mode, "variant": variant,
                             "selected_variant": variant == sel["selected_variant"],
                             "point_estimate_seed": seed == sel["selected_seed_for_point_estimates"],
                             "water": cond.water, "bubble_level": cond.bubble_level, "seed": seed,
                             "fit_split": split, "w": theta[0, 0], "lambda": theta[0, 1],
                             "alpha": theta[0, 2], "beta": theta[0, 3], "latent": z[0].tolist(),
                             "feature_time_s": t1 - t0, "inference_time_s": t2 - t1})
    out = output_dir(cfg, "amortized", f"estimates_{args.mode}")
    pd.DataFrame(rows).to_csv(out / "estimates.csv", index=False)
    write_run_record(cfg, out, f"estimate_{args.mode}", {"selection": sel})
    print(f"[A] wrote {len(rows)} estimates to {out / 'estimates.csv'}")


if __name__ == "__main__":
    main()
