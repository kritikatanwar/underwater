"""One-epoch timing benchmark on SYNTHETIC EG data only (no target CSVs, no full training).

Measures:
  1. synthetic record generation + feature extraction, per sample size and representation
  2. small synthetic library generation through src.synthetic.generate_split (parallel, as configured)
  3. one training epoch (+ validation pass) for every representation x loss x batch size,
     via src.train_mlp.train_one with max_epochs = 1
  4. checkpoint save / reload consistency and per-record inference time
  5. linear extrapolation of full-run cost from the configured sizes
Records only timings and sanity checks (finiteness, unit mean). No accuracy metrics are
reported: one epoch on a small library says nothing about estimator quality.

Usage:  .venv/bin/python -m benchmarks.one_epoch_benchmark [--n-train 4000]
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import resource
import time

import numpy as np
import torch

from src.config import environment_info, load_config, output_dir, torch_dtype
from src.eg_model import sample_eg
from src.mlp_model import load_checkpoint, predict_theta_np
from src.preprocess import extract_features, histogram_edges
from src.synthetic import generate_split, sample_prior
from src.train_mlp import train_one


def micro_generation(cfg, n_records=30, seed=5):
    """Per-record time: sampling and each feature representation, per sample size."""
    rng = np.random.default_rng(seed)
    theta = sample_prior(rng, n_records, cfg["synthetic"]["prior"])
    edges = histogram_edges(cfg["features"])
    out = {}
    for n in cfg["synthetic"]["sample_sizes"]:
        t_sample, t_feat = 0.0, {r: 0.0 for r in cfg["features"]["representations"]}
        for th in theta:
            t0 = time.perf_counter()
            x = sample_eg(rng, n, *th)
            x = x[x > 0] / x[x > 0].mean()
            t_sample += time.perf_counter() - t0
            for r in t_feat:
                t0 = time.perf_counter()
                extract_features(x, r, cfg["features"], edges)
                t_feat[r] += time.perf_counter() - t0
        out[str(n)] = {"sample_ms": 1e3 * t_sample / n_records,
                       **{f"features_{r}_ms": 1e3 * v / n_records for r, v in t_feat.items()}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=500)
    args = ap.parse_args()
    cfg0 = load_config(args.config)
    cfg = copy.deepcopy(cfg0)
    # In-memory overrides only (config files untouched)
    cfg["synthetic"].update(n_train=args.n_train, n_validation=args.n_val, n_test=args.n_test)
    cfg["train_amortized"]["max_epochs"] = 1
    cfg["train_amortized"]["variant_selection"] = "synthetic_val"     # never touches target data
    dtype = torch_dtype(cfg)
    out = output_dir(cfg, "benchmark")
    rec = {"scope": "one-epoch timing benchmark, synthetic EG data only; no target CSVs",
           "n_train": args.n_train, "n_val": args.n_val, "n_test": args.n_test,
           "torch_threads": torch.get_num_threads(), "machine": platform.machine(),
           "environment": environment_info()}

    t0 = time.perf_counter()
    rec["per_record_generation"] = micro_generation(cfg)
    rec["micro_generation_wall_s"] = time.perf_counter() - t0
    print("[bench] per-record generation:", json.dumps(rec["per_record_generation"], indent=1))

    syn, gen_t = {}, {}
    for k, (split, n) in enumerate([("train", args.n_train), ("validation", args.n_val), ("test", args.n_test)]):
        t0 = time.perf_counter()
        syn[split] = generate_split(cfg, split, n, cfg["synthetic"]["seed"] + 1000 * k)
        gen_t[split] = time.perf_counter() - t0
        print(f"[bench] generated {split}: {n} records in {gen_t[split]:.1f}s")
    rec["library_generation_s"] = gen_t
    rec["library_generation_s_per_record"] = sum(gen_t.values()) / (args.n_train + args.n_val + args.n_test)
    rec["library_all_finite"] = {s: bool(all(np.all(np.isfinite(v)) for v in d.values())) for s, d in syn.items()}

    runs = []
    gamma = cfg["train_amortized"]["pdf_loss_gammas"][0]
    for rep in cfg["features"]["representations"]:
        for loss, g in (("param", None), ("hybrid", gamma)):
            for bs in cfg["train_amortized"]["batch_sizes"]:
                r = train_one(cfg, syn, rep, loss, g, 1e-3, bs, 11, None, dtype)
                model, scaler = r["_model"], r["_scaler"]
                theta_hat, _ = predict_theta_np(model, scaler, syn["test"][f"X_{rep}"], dtype)
                um = np.abs(theta_hat[:, 0] * theta_hat[:, 1] + (1 - theta_hat[:, 0]) * theta_hat[:, 2] * theta_hat[:, 3] - 1)
                x1 = syn["test"][f"X_{rep}"][:1]
                times = []
                for _ in range(200):
                    t0 = time.perf_counter()
                    predict_theta_np(model, scaler, x1, dtype)
                    times.append(time.perf_counter() - t0)
                runs.append({"representation": rep, "loss": loss, "gamma": g, "batch_size": bs,
                             "epoch_plus_val_s": r["train_time_s"],
                             "train_loss_finite": bool(np.isfinite(r["best_val_loss"])),
                             "outputs_finite": bool(np.all(np.isfinite(theta_hat))),
                             "max_unit_mean_error": float(um.max()),
                             "inference_ms_per_record_median": 1e3 * float(np.median(times))})
                print(f"[bench] {rep:22s} {loss:6s} bs={bs:3d}: epoch {r['train_time_s']:.2f}s, "
                      f"infer {runs[-1]['inference_ms_per_record_median']:.3f} ms")
    rec["one_epoch_runs"] = runs

    # Checkpoint save / reload round trip (one variant)
    from src.mlp_model import save_checkpoint
    rep = cfg["features"]["representations"][0]
    r = train_one(cfg, syn, rep, "param", None, 1e-3, 64, 11, None, dtype)
    ck = out / "checkpoint_roundtrip"
    t0 = time.perf_counter()
    save_checkpoint(ck, r["_model"], r["_scaler"], np.ones(3), {"benchmark": True})
    m2, s2 = load_checkpoint(ck, dtype)
    a, _ = predict_theta_np(r["_model"], r["_scaler"], syn["test"][f"X_{rep}"], dtype)
    b, _ = predict_theta_np(m2, s2, syn["test"][f"X_{rep}"], dtype)
    rec["checkpoint_roundtrip"] = {"save_load_s": time.perf_counter() - t0, "max_abs_diff": float(np.max(np.abs(a - b)))}

    # Extrapolation to the configured full run (linear in records; epochs unknown -> range)
    full = cfg0["synthetic"]
    tc = cfg0["train_amortized"]
    n_full = full["n_train"] + full["n_validation"] + full["n_test"]
    scale = full["n_train"] / args.n_train
    n_variants_per_rep = ("param" in tc["losses"]) + ("hybrid" in tc["losses"]) * len(tc["pdf_loss_gammas"])
    runs_per_variant = len(tc["learning_rates"]) * len(tc["batch_sizes"]) + len(tc["seeds"])
    mean_epoch = {}
    for rr in runs:
        mean_epoch.setdefault((rr["loss"], rr["batch_size"]), []).append(rr["epoch_plus_val_s"])
    avg_epoch_full = float(np.mean([np.mean(v) for v in mean_epoch.values()])) * scale
    total_runs = len(cfg0["features"]["representations"]) * n_variants_per_rep * runs_per_variant
    rec["extrapolation"] = {
        "assumption": "time per epoch linear in n_train; generation linear in records; epochs between 30 and max_epochs",
        "full_library_records": n_full,
        "library_generation_s_est": rec["library_generation_s_per_record"] * n_full,
        "avg_epoch_s_at_full_n_train_est": avg_epoch_full,
        "approach_A_training_runs": total_runs,
        "approach_A_total_hours_if_30_epochs": total_runs * 30 * avg_epoch_full / 3600,
        "approach_A_total_hours_if_max_epochs": total_runs * tc["max_epochs"] * avg_epoch_full / 3600,
    }
    rec["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if platform.system() == "Darwin" else 1024)
    (out / "one_epoch_benchmark.json").write_text(json.dumps(rec, indent=2, default=str))
    print(json.dumps({k: rec[k] for k in ("library_generation_s", "checkpoint_roundtrip", "extrapolation", "peak_rss_MB")}, indent=2))


if __name__ == "__main__":
    main()
