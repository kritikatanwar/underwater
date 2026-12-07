"""Approach A: amortised supervised MLP trained ONLY on synthetic EG records.

Procedure
---------
1. For every experiment variant (feature representation x loss [x gamma]):
   a. hyper-parameter search over (learning rate, batch size) with the first seed,
      selected by synthetic-validation loss;
   b. retrain the selected setting with every seed in [train_amortized].seeds.
   Feature scaler and latent-target scales are fitted on the synthetic TRAIN split only.
   Early stopping and checkpoint selection use the synthetic VALIDATION split.
2. Parameter-recovery accuracy is measured on the synthetic TEST split
   (true parameters known; these are synthetic, not target, records).
3. Variant selection ([train_amortized].variant_selection):
   "synthetic_val"  -> lowest synthetic-validation loss (variants with different losses are
                       compared on the common latent-parameter term);
   "target_val_nll" -> lowest mean EG NLL on the target VALIDATION blocks.
   The target TEST blocks are never touched here.

Usage (later):  python -m src.train_mlp --config configs/default.toml
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import load_config, output_dir, set_seed, torch_dtype, write_run_record
from .losses import pdf_grid, supervised_loss
from .mlp_model import EGParameterMLP, MLPConfig, predict_theta_np, save_checkpoint
from .preprocess import StandardScaler, feature_dim

PARAM_NAMES = ("w", "lambda", "alpha", "beta")


def load_synthetic(cfg: dict) -> dict[str, dict]:
    d = output_dir(cfg, "synthetic")
    out = {}
    for split in ("train", "validation", "test"):
        p = d / f"synthetic_{split}.npz"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run `python -m src.synthetic` first")
        with np.load(p) as f:
            out[split] = {k: f[k] for k in f.files}
    return out


def variant_tag(rep: str, loss: str, gamma: float | None) -> str:
    return f"{rep}__{loss}" + (f"_g{gamma:g}" if loss == "hybrid" else "")


def train_one(cfg, syn, rep, loss, gamma, lr, bs, seed, out_dir: Path | None, dtype) -> dict:
    tcfg, mcfg = cfg["train_amortized"], cfg["model"]
    set_seed(seed)
    xtr, xva = syn["train"][f"X_{rep}"], syn["validation"][f"X_{rep}"]
    ztr, zva = syn["train"]["latent"], syn["validation"]["latent"]
    scaler = StandardScaler.fit(xtr)                         # training data only
    latent_scale = ztr.std(axis=0)                           # training data only
    T = lambda a: torch.as_tensor(a, dtype=dtype)
    Xtr, Xva, Ztr, Zva = T(scaler.transform(xtr)), T(scaler.transform(xva)), T(ztr), T(zva)
    s = T(latent_scale)
    grid = pdf_grid(cfg["pdf_loss"], dtype)

    model = EGParameterMLP(MLPConfig(input_dim=feature_dim(rep, cfg["features"]),
                                     hidden_dims=list(mcfg["hidden_dims"]), activation=mcfg["activation"],
                                     dropout=mcfg["dropout"], representation=rep)).to(dtype)
    if mcfg["init_output_bias_from_targets"]:
        model.init_output_bias(ztr.mean(axis=0))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(3, tcfg["patience"] // 3)) \
        if tcfg["lr_scheduler"] == "plateau" else None
    g = torch.Generator().manual_seed(seed)

    def evaluate(X, Z):
        model.eval()
        with torch.no_grad():
            tot, parts = supervised_loss(model(X), Z, s, loss, gamma or 0.0, grid)
        return float(tot), {k: float(v) for k, v in parts.items()}

    hist, best, best_state, bad = [], np.inf, None, 0
    t0 = time.perf_counter()
    for epoch in range(1, tcfg["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        run, nb = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            l, _ = supervised_loss(model(Xtr[idx]), Ztr[idx], s, loss, gamma or 0.0, grid)
            if not torch.isfinite(l):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            l.backward()
            if tcfg["grad_clip_norm"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip_norm"])
            opt.step()
            run, nb = run + float(l), nb + 1
        vl, vparts = evaluate(Xva, Zva)
        if sched:
            sched.step(vl)
        hist.append({"epoch": epoch, "train_loss": run / nb, "val_loss": vl, "val_param": vparts["param"],
                     "val_pdf": vparts["pdf"], "lr": opt.param_groups[0]["lr"]})
        if vl < best - 1e-12:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    _, vparts = evaluate(Xva, Zva)
    result = {"representation": rep, "loss": loss, "gamma": gamma, "lr": lr, "batch_size": bs, "seed": seed,
              "best_val_loss": best, "best_val_param": vparts["param"], "best_val_pdf": vparts["pdf"],
              "epochs_run": len(hist), "best_epoch": int(np.argmin([h["val_loss"] for h in hist]) + 1),
              "train_time_s": train_time}
    if out_dir is not None:
        save_checkpoint(out_dir, model, scaler, latent_scale, extra=result)
        (out_dir / "history.json").write_text(json.dumps(hist, indent=2))
        plot_history(hist, out_dir / "loss_curve.png", f"{variant_tag(rep, loss, gamma)} seed {seed}")
    result["_model"], result["_scaler"] = model, scaler
    return result


def plot_history(hist: list[dict], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.semilogy(e, [h["train_loss"] for h in hist], label="train")
    ax.semilogy(e, [h["val_loss"] for h in hist], label="validation (synthetic)")
    ax.set(xlabel="epoch", ylabel="loss", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def synthetic_test_recovery(model, scaler, syn_test: dict, rep: str, dtype) -> dict:
    """Parameter-recovery metrics on the synthetic TEST split (ground truth known)."""
    t0 = time.perf_counter()
    theta_hat, z_hat = predict_theta_np(model, scaler, syn_test[f"X_{rep}"], dtype)
    infer_time = (time.perf_counter() - t0) / len(theta_hat)
    theta, z = syn_test["theta"], syn_test["latent"]
    out = {"n_records": int(len(theta)), "inference_time_per_record_s": infer_time,
           "all_finite": bool(np.all(np.isfinite(theta_hat))),
           "max_unit_mean_error": float(np.max(np.abs(theta_hat[:, 0] * theta_hat[:, 1]
                                                       + (1 - theta_hat[:, 0]) * theta_hat[:, 2] * theta_hat[:, 3] - 1)))}
    for j, name in enumerate(PARAM_NAMES):
        rel = np.abs(theta_hat[:, j] - theta[:, j]) / np.abs(theta[:, j])
        out[f"{name}_median_rel_err"] = float(np.median(rel))
        out[f"{name}_mae"] = float(np.mean(np.abs(theta_hat[:, j] - theta[:, j])))
    for j, name in enumerate(("logit_w", "logit_q", "log_c")):
        out[f"{name}_rmse"] = float(np.sqrt(np.mean((z_hat[:, j] - z[:, j]) ** 2)))
    si = lambda t: 2 * t[:, 0] * t[:, 1] ** 2 + (1 - t[:, 0]) * t[:, 2] * t[:, 3] ** 2 * (1 + t[:, 2]) - 1
    out["si_median_rel_err"] = float(np.median(np.abs(si(theta_hat) - si(theta)) / np.abs(si(theta))))
    return out


def target_validation_nll(model, scaler, rep, cfg, conditions, dtype) -> dict:
    """Mean EG NLL on each target condition's VALIDATION block (θ estimated from the
    configured estimation block, which is never the test block)."""
    from .eg_model import eg_nll
    from .preprocess import extract_features
    est_split = cfg["estimation"]["estimate_from_split"]
    if est_split == "test":
        raise ValueError("estimate_from_split must not be 'test' during model selection")
    out = {}
    for c in conditions:
        f = extract_features(c.block(est_split), rep, cfg["features"])
        th, _ = predict_theta_np(model, scaler, f[None, :], dtype)
        out[c.key] = eg_nll(c.block("validation"), *th[0])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--representations", nargs="*", default=None, help="override [features].representations")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tcfg = cfg["train_amortized"]
    dtype = torch_dtype(cfg)
    root = output_dir(cfg, "amortized")
    syn = load_synthetic(cfg)
    reps = args.representations or cfg["features"]["representations"]
    variants = [(r, "param", None) for r in reps if "param" in tcfg["losses"]]
    variants += [(r, "hybrid", g) for r in reps if "hybrid" in tcfg["losses"] for g in tcfg["pdf_loss_gammas"]]

    conditions = None
    if tcfg["variant_selection"] == "target_val_nll":
        from .data_loader import load_all_conditions
        conditions = load_all_conditions(cfg)

    summary = []
    for rep, loss, gamma in variants:
        tag = variant_tag(rep, loss, gamma)
        # (a) hyper-parameter search with the first seed (synthetic validation only)
        search = []
        for lr in tcfg["learning_rates"]:
            for bs in tcfg["batch_sizes"]:
                r = train_one(cfg, syn, rep, loss, gamma, lr, bs, tcfg["seeds"][0], None, dtype)
                search.append({k: v for k, v in r.items() if not k.startswith("_")})
                print(f"[A] {tag} lr={lr} bs={bs}: val={r['best_val_loss']:.5g}")
        best_hp = min(search, key=lambda r: r["best_val_loss"])
        (output_dir(cfg, "amortized", tag) / "hparam_search.json").write_text(json.dumps(search, indent=2))
        # (b) retrain with all seeds
        for seed in tcfg["seeds"]:
            d = output_dir(cfg, "amortized", tag, f"seed{seed}")
            r = train_one(cfg, syn, rep, loss, gamma, best_hp["lr"], best_hp["batch_size"], seed, d, dtype)
            rec = {k: v for k, v in r.items() if not k.startswith("_")}
            rec["variant"] = tag
            rec["synthetic_test"] = synthetic_test_recovery(r["_model"], r["_scaler"], syn["test"], rep, dtype)
            if conditions is not None:
                rec["target_val_nll"] = target_validation_nll(r["_model"], r["_scaler"], rep, cfg, conditions, dtype)
                rec["target_val_nll_mean"] = float(np.mean(list(rec["target_val_nll"].values())))
            (d / "summary.json").write_text(json.dumps(rec, indent=2))
            summary.append(rec)

    # (3) variant selection (never uses target test blocks)
    by_variant: dict[str, list[dict]] = {}
    for r in summary:
        by_variant.setdefault(r["variant"], []).append(r)
    key = "target_val_nll_mean" if tcfg["variant_selection"] == "target_val_nll" else "best_val_param"
    scores = {v: float(np.mean([r[key] for r in rs])) for v, rs in by_variant.items()}
    chosen = min(scores, key=scores.get)
    best_seed = min(by_variant[chosen], key=lambda r: r[key])["seed"]
    selection = {"criterion": key, "scores": scores, "selected_variant": chosen,
                 "selected_seed_for_point_estimates": best_seed, "all_seeds": tcfg["seeds"],
                 "note": "Selection never used target test blocks."}
    (root / "selection.json").write_text(json.dumps(selection, indent=2))
    (root / "training_summary.json").write_text(json.dumps(summary, indent=2))
    write_run_record(cfg, root, "train_amortized")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
