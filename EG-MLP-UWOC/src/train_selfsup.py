"""Approach B: self-supervised likelihood-based MLP optimisation (NO parameter labels).

For each channel condition separately, the same MLP architecture maps that
condition's feature vector (from the estimation block) to (w, q, c) and is trained
to minimise the EG negative log-likelihood of the condition's observed samples:

    L_NLL(phi) = -(1/N) sum_i ln f_I(I_i; theta(MLP_phi(features)))

IMPORTANT interpretation: with a single input vector, this is maximum-likelihood
estimation of the EG parameters carried out by gradient descent through an
over-parameterised MLP. It optimises the same objective as the paper's EM
algorithm. It is reported as a separate experiment and must not be presented as
the amortised estimator (Approach A), which is the proposed method.

Data use per condition (mode "split", default):
  estimation block (train)   -> gradient steps
  validation block           -> early stopping / checkpoint choice
  test block                 -> never touched here (used only by src.evaluate)
Mode "full" (paper-style, labelled as in-sample): trains on the full record for the
number of steps selected in split mode for that condition/seed, with no held-out data.

Usage (later):  python -m src.train_selfsup --config configs/default.toml [--mode split|full]
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch

from .config import load_config, output_dir, set_seed, torch_dtype, write_run_record
from .data_loader import load_all_conditions
from .losses import nll_loss
from .mlp_model import EGParameterMLP, MLPConfig, load_checkpoint, save_checkpoint
from .parameterization import latent_to_theta
from .preprocess import StandardScaler, extract_features, feature_dim


def amortized_init(cfg: dict):
    sel_path = output_dir(cfg, "amortized") / "selection.json"
    if not sel_path.exists():
        raise FileNotFoundError("Approach B with init='amortized' needs Approach A first (src.train_mlp).")
    sel = json.loads(sel_path.read_text())
    ck = output_dir(cfg, "amortized", sel["selected_variant"], f"seed{sel['selected_seed_for_point_estimates']}")
    return ck, sel


def build_model(cfg: dict, dtype, seed: int):
    scfg = cfg["train_selfsup"]
    set_seed(seed)
    if scfg["init"] == "amortized":
        ck, sel = amortized_init(cfg)
        model, scaler = load_checkpoint(ck, dtype)
        return model, scaler, model.config.representation, str(ck)
    rep = scfg.get("representation", cfg["features"]["representations"][0])
    model = EGParameterMLP(MLPConfig(input_dim=feature_dim(rep, cfg["features"]),
                                     hidden_dims=list(cfg["model"]["hidden_dims"]),
                                     activation=cfg["model"]["activation"], representation=rep)).to(dtype)
    d = feature_dim(rep, cfg["features"])
    # A single feature vector cannot define a scaler; identity scaling is used (documented).
    return model, StandardScaler(np.zeros(d), np.ones(d)), rep, "scratch"


def fit_condition(cfg, cond, seed, dtype, mode: str, fixed_steps: int | None = None) -> dict:
    scfg = cfg["train_selfsup"]
    model, scaler, rep, init_from = build_model(cfg, dtype, seed)
    model.train()
    est_block = cond.block("full" if mode == "full" else cfg["estimation"]["estimate_from_split"])
    val_block = cond.block("full" if mode == "full" else "validation")
    feat = torch.as_tensor(scaler.transform(extract_features(est_block, rep, cfg["features"])), dtype=dtype)
    x_tr, x_va = torch.as_tensor(est_block, dtype=dtype), torch.as_tensor(val_block, dtype=dtype)
    opt = torch.optim.Adam(model.parameters(), lr=scfg["learning_rate"])
    g = torch.Generator().manual_seed(seed)
    mb = scfg["samples_per_step"]
    max_steps = fixed_steps if fixed_steps is not None else scfg["max_steps"]

    def val_nll():
        with torch.no_grad():
            return float(nll_loss(x_va, model(feat)))

    best, best_state, best_step, bad, hist = val_nll(), copy.deepcopy(model.state_dict()), 0, 0, []
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        xb = x_tr if mb == 0 else x_tr[torch.randint(len(x_tr), (mb,), generator=g)]
        opt.zero_grad()
        loss = nll_loss(xb, model(feat))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{cond.key}: non-finite NLL at step {step}")
        loss.backward()
        opt.step()
        if step % scfg["eval_every"] == 0 or step == max_steps:
            v = val_nll()
            hist.append({"step": step, "train_nll": float(loss), "val_nll": v})
            if fixed_steps is None:
                if v < best - 1e-10:
                    best, best_state, best_step, bad = v, copy.deepcopy(model.state_dict()), step, 0
                else:
                    bad += 1
                    if bad >= scfg["patience_evals"]:
                        break
    if fixed_steps is not None:            # full mode: no held-out data, take the final state
        best_state, best_step, best = copy.deepcopy(model.state_dict()), max_steps, val_nll()
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        z = model(feat)
        theta = latent_to_theta(z)[0].double().numpy()
    out_dir = output_dir(cfg, "selfsup", mode, cond.key, f"seed{seed}")
    save_checkpoint(out_dir, model, scaler, np.ones(3), extra={"init_from": init_from, "mode": mode})
    (out_dir / "history.json").write_text(json.dumps(hist, indent=2))
    return {"method": "MLP-B (self-supervised NLL)", "mode": mode, "water": cond.water,
            "bubble_level": cond.bubble_level, "seed": seed, "representation": rep, "init_from": init_from,
            "w": theta[0], "lambda": theta[1], "alpha": theta[2], "beta": theta[3],
            "latent": z[0].double().numpy().tolist(), "best_step": best_step,
            "selection_nll": best, "train_time_s": train_time}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--mode", choices=["split", "full"], default="split")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dtype = torch_dtype(cfg)
    conditions = load_all_conditions(cfg)
    rows = []
    steps_from_split = {}
    if args.mode == "full":
        p = output_dir(cfg, "selfsup", "split") / "estimates.csv"
        if not p.exists():
            raise FileNotFoundError("run --mode split first; full mode reuses its selected step counts")
        df = pd.read_csv(p, dtype={"bubble_level": str})
        steps_from_split = {(r.water, r.bubble_level, r.seed): int(r.best_step) for r in df.itertuples()}
    for cond in conditions:
        for seed in cfg["train_selfsup"]["seeds"]:
            fixed = steps_from_split.get((cond.water, cond.bubble_level, seed)) if args.mode == "full" else None
            if args.mode == "full" and fixed is None:
                fixed = cfg["train_selfsup"]["max_steps"]
            r = fit_condition(cfg, cond, seed, dtype, args.mode, fixed)
            print(f"[B] {cond.key} seed {seed}: step {r['best_step']}")
            rows.append(r)
    out = output_dir(cfg, "selfsup", args.mode)
    pd.DataFrame(rows).to_csv(out / "estimates.csv", index=False)
    write_run_record(cfg, out, f"selfsup_{args.mode}")


if __name__ == "__main__":
    main()
