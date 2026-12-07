"""EM baseline exactly following Sec. III-B / Algorithm 1 of Zedini et al. (2017).

E-step (Eqs. 5-6), in log space for stability:
    z1_i = w f_exp(I_i) / (w f_exp(I_i) + (1-w) f_gm(I_i)),   z2_i = 1 - z1_i
M-step:
    w      = (1/N) sum z1_i                                                  (9)
    lambda = sum z1_i I_i / sum z1_i                                         (10)
    alpha  <- alpha - [ln alpha - psi(alpha) - ln(sum z2 I / sum z2)
                        + sum z2 ln I / sum z2] / [1/alpha - psi'(alpha)]    (11)
    beta   = sum z2_i I_i / (alpha sum z2_i)                                 (12)
Stop when the parameter change is below eps                                  (13)

Implementation choices (documented, configurable in [em]):
  * alpha_update = "paper_single_newton": one Newton step of Eq. (11) per EM iteration,
    as written in the paper (a generalised-EM step). "full_newton": iterate Eq. (11)
    to convergence inside each M-step.
  * Safeguard: if a Newton step gives alpha <= 0 or a non-finite value, alpha is halved
    instead (positivity is required by Eq. (1)). The number of safeguard activations
    is recorded.
  * Eq. (13) is applied to the maximum RELATIVE change of (w, lambda, alpha, beta),
    because alpha (~1e3) and beta (~1e-4) differ by 7 orders of magnitude and an
    absolute norm would be dominated by alpha.
  * Initialisation: (w, lambda, alpha) from [em].inits with beta from E[I]=1 (paper:
    "initial values such that E[I]=1"). Several starts; the highest log-likelihood wins.
  * If sum z1 underflows to 0 (w -> 0, as in the paper's BL = 0 rows), lambda keeps its
    previous value because Eq. (10) is 0/0 there; this is recorded.
  * Unit mean: with z1 + z2 = 1, Eqs. (9), (10), (12) give
    w lambda + (1-w) alpha beta = mean(I) exactly after every M-step, so E[I] = 1
    holds whenever the data block is normalised (its sample mean is 1).

Usage (later):  python -m src.em_baseline --config configs/default.toml [--mode split|full]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.special import digamma, polygamma

from .config import load_config, output_dir, write_run_record
from .eg_model import exp_logpdf, gamma_logpdf


def _newton_alpha(alpha: float, s: float) -> tuple[float, bool]:
    """One step of Eq. (11) for ln a - psi(a) = s  (s = ln mean - mean ln >= 0)."""
    g = np.log(alpha) - digamma(alpha) - s
    dg = 1.0 / alpha - polygamma(1, alpha)
    new = alpha - g / dg
    if not np.isfinite(new) or new <= 0:
        return alpha / 2.0, True
    return float(new), False


def em_fit(x: np.ndarray, init: tuple[float, float, float], max_iter: int, tol: float,
           alpha_update: str = "paper_single_newton") -> dict:
    x = np.asarray(x, dtype=float)
    lx = np.log(x)
    N = x.size
    w, lam, alpha = map(float, init)
    if not (0 < w < 1 and 0 < w * lam < 1):
        raise ValueError("initial values must satisfy 0<w<1 and 0<w*lambda<1 (so that E[I]=1 gives beta>0)")
    beta = (1.0 - w * lam) / ((1.0 - w) * alpha)
    theta = np.array([w, lam, alpha, beta])
    ll_trace, safeguards, lambda_frozen, converged = [], 0, 0, False
    t0 = time.perf_counter()
    for it in range(1, max_iter + 1):
        # ---- E-step (5)-(6) ----
        a = np.log(w) + exp_logpdf(x, lam)
        b = np.log1p(-w) + gamma_logpdf(x, alpha, beta)
        lse = np.logaddexp(a, b)
        ll_trace.append(float(lse.sum()))
        z1 = np.exp(a - lse)
        z2 = np.exp(b - lse)          # computed directly (no 1 - z1 cancellation)
        s1, s2 = z1.sum(), z2.sum()
        if not (s2 > 0 and np.isfinite(s2)):
            raise FloatingPointError("Gamma responsibilities vanished (w -> 1); Eqs. (11)-(12) undefined")
        # ---- M-step (9)-(12) ----
        w_new = s1 / N
        if s1 > 0 and w_new > 0:
            lam_new = float((z1 * x).sum() / s1)
        else:
            lam_new, w_new = lam, max(w_new, np.finfo(float).tiny)
            lambda_frozen += 1
        w_new = min(w_new, 1.0 - np.finfo(float).eps)
        mean2 = (z2 * x).sum() / s2
        s = np.log(mean2) - (z2 * lx).sum() / s2
        if alpha_update == "paper_single_newton":
            alpha_new, sg = _newton_alpha(alpha, s)
            safeguards += sg
        elif alpha_update == "full_newton":
            alpha_new = alpha
            for _ in range(100):
                prev = alpha_new
                alpha_new, sg = _newton_alpha(alpha_new, s)
                safeguards += sg
                if abs(alpha_new - prev) <= 1e-12 * prev:
                    break
        else:
            raise ValueError(alpha_update)
        beta_new = mean2 / alpha_new
        new = np.array([w_new, lam_new, alpha_new, beta_new])
        rel = np.max(np.abs(new - theta) / np.maximum(np.abs(theta), 1e-300))
        theta = new
        w, lam, alpha, beta = theta
        if rel < tol:
            converged = True
            break
    final_ll = float(np.logaddexp(np.log(w) + exp_logpdf(x, lam),
                                  np.log1p(-w) + gamma_logpdf(x, alpha, beta)).sum())
    ll = np.asarray(ll_trace + [final_ll])
    return {"w": w, "lambda": lam, "alpha": alpha, "beta": beta, "iterations": it, "converged": converged,
            "loglik": final_ll, "mean_nll": -final_ll / N, "time_s": time.perf_counter() - t0,
            "alpha_safeguards": int(safeguards), "lambda_frozen_iters": int(lambda_frozen),
            "loglik_decreases": int(np.sum(np.diff(ll) < -1e-9 * np.abs(ll[:-1]))),
            "unit_mean": w * lam + (1 - w) * alpha * beta, "init": list(init)}


def em_multistart(x: np.ndarray, emcfg: dict) -> tuple[dict, list[dict]]:
    runs = []
    for init in emcfg["inits"]:
        try:
            runs.append(em_fit(x, tuple(init), emcfg["max_iter"], emcfg["tol"], emcfg["alpha_update"]))
        except (ValueError, FloatingPointError) as e:
            runs.append({"init": init, "error": str(e), "loglik": -np.inf})
    best = max(runs, key=lambda r: r["loglik"])
    return best, runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--mode", choices=["split", "full"], default="split")
    args = ap.parse_args()
    cfg = load_config(args.config)
    from .data_loader import load_all_conditions
    rows, all_runs = [], []
    split = "full" if args.mode == "full" else cfg["estimation"]["estimate_from_split"]
    for cond in load_all_conditions(cfg):
        best, runs = em_multistart(cond.block(split), cfg["em"])
        rows.append({"method": "EM (paper Alg. 1, this data)", "mode": args.mode, "water": cond.water,
                     "bubble_level": cond.bubble_level, "seed": None, "fit_split": split,
                     **{k: v for k, v in best.items() if k != "init"}, "best_init": best["init"]})
        for r in runs:
            all_runs.append({"water": cond.water, "bubble_level": cond.bubble_level, **r})
        print(f"[EM] {cond.key}: converged={best.get('converged')} iters={best.get('iterations')}")
    out = output_dir(cfg, "em", args.mode)
    pd.DataFrame(rows).to_csv(out / "estimates.csv", index=False)
    pd.DataFrame(all_runs).to_csv(out / "all_starts.csv", index=False)
    write_run_record(cfg, out, f"em_{args.mode}")


if __name__ == "__main__":
    main()
