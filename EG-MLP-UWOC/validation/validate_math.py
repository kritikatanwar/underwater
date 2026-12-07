"""Mathematical validation of the EG implementation and the (w, q, c) parameterisation.

Uses NO target data and NO training. Run before any training:
    .venv/bin/python -m validation.validate_math        (from the project root)

Tests (results -> outputs/validation/math_validation.json and .md):
 T1  Stable log-PDF == literal Eq. (1), checked against 50-digit mpmath evaluation
 T2  CDF: scipy gammainc vs mpmath; F(0)=0, F(inf)=1, monotone; dF/dx == PDF;
     integral_0^x f == F(x)
 T3  PDF integrates to 1 (adaptive quadrature split at the Gamma lobe)
 T4  Moments: Eq. (2) vs numerical integration; Eq. (4) vs Eq. (3) for normalised theta;
     Monte-Carlo check of mean and SI with sample_eg; KS of samples vs CDF
 T5  Parameterisation: theta -> z -> theta round trip; |E[I]-1| over 1e6 random latents
     (float64 and float32), including extreme latents; finiteness
 T6  Conditioning: singular values of d(ln w, ln lambda, ln alpha, ln beta)/dz;
     saturation of dw/du_w
 T7  PyTorch log-PDF == NumPy log-PDF (float64, float32); autograd gradcheck;
     finite NLL gradients at extreme latents
 T8  Paper Table I: unit mean, Eq. (4) vs printed SI, representability in (w, q, c)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import torch
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eg_model import (eg_cdf, eg_logpdf, eg_pdf, raw_moment, sample_eg,  # noqa: E402
                          scintillation_index_eq4, scintillation_index_general, theoretical_mean)
from src.metrics import pdf_integral  # noqa: E402
from src.paper_reference import paper_table  # noqa: E402
from src.parameterization import (W_EPS, eg_logpdf_latent, latent_to_log_params,  # noqa: E402
                                   latent_to_theta, latent_to_theta_np, theta_to_latent_np)



def representable(th):
    # Parameterisation domain: 0 < w < 1 - W_EPS and 0 < w*lambda < 1
    return 0 < th[0] < 1 - W_EPS and 0 < th[0] * th[1] < 1

mp.mp.dps = 50


def normalized(w, lam, alpha):
    q = w * lam
    return (w, lam, alpha, (1 - q) / ((1 - w) * alpha))


TEST_THETAS = [normalized(*t) for t in [
    (0.3, 0.5, 0.05), (0.3, 0.5, 0.5), (0.3, 0.5, 1.0), (0.3, 0.5, 5.0), (0.5, 0.2, 100.0),
    (0.2, 0.5, 1e4), (0.2, 0.5, 1e5), (1e-18, 0.98, 4272.7), (1e-6, 1.0, 50.0), (0.95, 1.0, 3.0),
    (1 - 1e-9, 1.0, 2.0), (0.574, 0.1853, 5.6545),
    # small-t regime: Gamma mean ~2.5e5, so I/(alpha beta) reaches ~4e-14 on the grid
    (1 - 2e-6, 0.5, 0.5)]]
X_GRID = np.unique(np.concatenate([np.geomspace(1e-8, 30, 400), np.linspace(0.9, 1.1, 200)]))


def mp_logpdf(x, w, lam, a, b):
    x, w, lam, a, b = map(mp.mpf, (x, w, lam, a, b))
    f = w / lam * mp.e ** (-x / lam) + (1 - w) * x ** (a - 1) * mp.e ** (-x / b) / (b ** a * mp.gamma(a))
    return mp.log(f)


def mp_reg_lower_gamma(a, z):
    """50-digit reference for P(a, z). mpmath's lower-gamma power series needs ~z terms,
    which fails for z ~ 1e6 (alpha = 1e5 stress case); for z > a the exact identity
    P(a, z) = 1 - Q(a, z) is used, with Q evaluated by mpmath's continued fraction."""
    a, z = mp.mpf(a), mp.mpf(z)
    if z <= a:
        return mp.gammainc(a, 0, z, regularized=True)
    return 1 - mp.gammainc(a, z, mp.inf, regularized=True)


def t1_pdf():
    worst = 0.0
    for th in TEST_THETAS:
        xs = X_GRID[::4]
        ours = eg_logpdf(xs, *th)
        ref = np.array([float(mp_logpdf(x, *th)) for x in xs])
        ok = np.isfinite(ref)
        worst = max(worst, float(np.max(np.abs(ours[ok] - ref[ok]))))
    return {"max_abs_logpdf_error_vs_mpmath": worst, "pass": worst < 1e-8}


def t2_cdf():
    res = {"max_abs_cdf_error_vs_mpmath": 0.0, "max_rel_derivative_error": 0.0,
           "max_abs_integral_vs_cdf": 0.0, "monotone": True, "F0": [], "Finf": []}
    for th in TEST_THETAS:
        w, lam, a, b = th
        xs = X_GRID[::8]
        ours = eg_cdf(xs, *th)
        ref = np.array([float(w * (1 - mp.e ** (-mp.mpf(x) / lam)) + (1 - w) * mp_reg_lower_gamma(a, mp.mpf(x) / b))
                        for x in xs])
        res["max_abs_cdf_error_vs_mpmath"] = max(res["max_abs_cdf_error_vs_mpmath"], float(np.max(np.abs(ours - ref))))
        dense = np.linspace(1e-6, 20, 200001)
        F = eg_cdf(dense, *th)
        res["monotone"] &= bool(np.all(np.diff(F) >= -1e-15))
        res["F0"].append(float(eg_cdf(np.array([0.0]), *th)[0]))
        res["Finf"].append(float(eg_cdf(np.array([1e8]), *th)[0]))
        for x in (0.3, 1.0, 2.5):
            h = 1e-6 * min(x, np.sqrt(a) * b)      # step small w.r.t. both x and the Gamma width
            num = (eg_cdf(np.array([x + h]), *th)[0] - eg_cdf(np.array([x - h]), *th)[0]) / (2 * h)
            pdf = eg_pdf(np.array([x]), *th)[0]
            if pdf > 1e-6:
                res["max_rel_derivative_error"] = max(res["max_rel_derivative_error"], abs(num - pdf) / pdf)
            integ = quad(lambda t: float(eg_pdf(t, *th)), 0, x, points=[p for p in (a * b,) if 0 < p < x],
                         limit=400)[0]
            res["max_abs_integral_vs_cdf"] = max(res["max_abs_integral_vs_cdf"], abs(integ - eg_cdf(np.array([x]), *th)[0]))
    res["pass"] = (res["max_abs_cdf_error_vs_mpmath"] < 1e-10 and res["monotone"]
                   and max(res["F0"]) == 0.0 and min(res["Finf"]) > 1 - 1e-12
                   and res["max_rel_derivative_error"] < 1e-4 and res["max_abs_integral_vs_cdf"] < 1e-7)
    return res


def t3_integral():
    vals = [pdf_integral(th)["quad_integral"] for th in TEST_THETAS]
    err = float(np.max(np.abs(np.array(vals) - 1)))
    return {"integrals": vals, "max_abs_error": err, "pass": err < 1e-6}


def log_space_moment(n, th):
    """Reference E[I^n] = integral of e^{(n+1)u} f(e^u) du (substitution I = e^u), split at the
    log-scale of every component so multi-scale mixtures (scales 1e-5 ... 1e7) are resolved."""
    w, lam, a, b = th
    m, sd = a * b, np.sqrt(a) * b
    marks = [np.log(lam), np.log(m), np.log(b), np.log(m + 12 * sd), np.log(lam) + np.log(80.0),
             np.log(b * (a + 80 + 12 * np.sqrt(a)))]
    if m - 12 * sd > 0:
        marks.append(np.log(m - 12 * sd))
    lo, hi = -80.0, max(marks) + 3.0
    pts = sorted({lo, hi, *[v for v in marks if lo < v < hi]})
    g = lambda u: float(np.exp((n + 1) * u) * eg_pdf(np.exp(u), *th))
    return sum(quad(g, p0, p1, limit=500, epsabs=0, epsrel=1e-12)[0] for p0, p1 in zip(pts[:-1], pts[1:]))


def t4_moments():
    out = {"max_rel_moment_error": 0.0, "max_abs_eq4_vs_eq3": 0.0, "max_abs_mean_error": 0.0, "mc": []}
    rng = np.random.default_rng(7)
    for th in TEST_THETAS:
        w, lam, a, b = th
        out["max_abs_mean_error"] = max(out["max_abs_mean_error"], abs(theoretical_mean(*th) - 1))
        out["max_abs_eq4_vs_eq3"] = max(out["max_abs_eq4_vs_eq3"],
                                        abs(scintillation_index_eq4(*th) - scintillation_index_general(*th)))
        for n in (1, 2):
            num = log_space_moment(n, th)
            out["max_rel_moment_error"] = max(out["max_rel_moment_error"], abs(num - raw_moment(n, *th)) / raw_moment(n, *th))
        x = sample_eg(rng, 2_000_000, *th)
        si_t = scintillation_index_eq4(*th)
        xs = np.sort(x)
        F = eg_cdf(xs, *th)
        ks = float(max(np.max(np.arange(1, len(xs) + 1) / len(xs) - F), np.max(F - np.arange(len(xs)) / len(xs))))
        out["mc"].append({"theta": th, "expected_gamma_draws": float((1 - w) * len(x)),
                          "mc_mean": float(x.mean()), "mc_si": float(x.var() / x.mean() ** 2),
                          "theory_si": si_t, "ks_2e6": ks, "ks_crit_1pct": 1.63 / np.sqrt(len(xs))})
    out["pass"] = (out["max_rel_moment_error"] < 1e-6 and out["max_abs_eq4_vs_eq3"] < 1e-8
                   and out["max_abs_mean_error"] < 1e-12 and all(r["ks_2e6"] < r["ks_crit_1pct"] for r in out["mc"]))
    return out


def t5_parameterization():
    reps = [t for t in TEST_THETAS if representable(t)]
    th = np.array(reps)
    back = latent_to_theta_np(theta_to_latent_np(th))
    rt = float(np.max(np.abs(back - th) / th))
    rng = np.random.default_rng(3)
    z = np.concatenate([rng.normal(0, 3, (900_000, 3)), rng.uniform(-60, 60, (100_000, 3))])
    res = {"round_trip_max_rel_error": rt, "n_round_trip_thetas": len(reps),
           "excluded_not_representable": [t for t in TEST_THETAS if not representable(t)]}
    for name, dt in (("float64", torch.float64), ("float32", torch.float32)):
        t = latent_to_theta(torch.as_tensor(z, dtype=dt)).double().numpy()
        finite = np.all(np.isfinite(t), axis=1)
        pos = finite & (t[:, 0] > 0) & (t[:, 0] < 1) & np.all(t[:, 1:] > 0, axis=1)
        mean = t[pos, 0] * t[pos, 1] + (1 - t[pos, 0]) * t[pos, 2] * t[pos, 3]
        err = np.abs(mean - 1)
        # Recomputing E[I] from STORED (w, lambda, alpha, beta) carries an unavoidable rounding
        # error ~ eps / (1 - w) from forming 1 - w; E[I] = 1 itself holds exactly in exact arithmetic.
        # First-order rounding bound: forming 1 - w from stored w (eps / (1 - w)) plus exp()
        # amplification of the log-space arguments (eps * |ln theta_j|) for lambda, alpha, beta.
        eps = np.finfo(np.float64 if dt == torch.float64 else np.float32).eps
        logs = np.abs(np.log(t[pos])).sum(axis=1)
        bound = 4 * eps * (1 + 1 / (1 - t[pos, 0]) + logs)
        res[name] = {"fraction_finite_and_valid": float(pos.mean()),
                     "max_abs_unit_mean_error": float(err.max()),
                     "p99_abs_unit_mean_error": float(np.quantile(err, 0.99)),
                     "median_abs_unit_mean_error": float(np.median(err)),
                     "max_error_over_rounding_bound": float(np.max(err / bound)),
                     "max_w": float(t[pos, 0].max())}
    f64 = res["float64"]
    res["pass"] = (rt < 1e-10 and f64["fraction_finite_and_valid"] == 1.0
                   and f64["max_error_over_rounding_bound"] <= 1.0)
    return res


def t6_conditioning():
    rng = np.random.default_rng(5)
    z = torch.as_tensor(np.concatenate([rng.normal(0, 3, (2000, 3)), rng.uniform(-40, 40, (500, 3))]),
                        dtype=torch.float64)
    conds, maxabs = [], 0.0
    for zi in z:
        J = torch.autograd.functional.jacobian(
            lambda v: torch.stack([latent_to_log_params(v)[k] for k in ("log_w", "log_lambda", "log_alpha", "log_beta")]), zi)
        s = torch.linalg.svdvals(J)
        conds.append(float(s[0] / s[-1]) if s[-1] > 0 else np.inf)
        maxabs = max(maxabs, float(J.abs().max()))
    uw = np.array([-41.0, -20, -5, 0, 5, 20])
    return {"log_jacobian_max_abs_entry": maxabs, "log_jacobian_condition_median": float(np.median(conds)),
            "log_jacobian_condition_max_finite": float(np.max([c for c in conds if np.isfinite(c)])),
            "dw_du_at_uw": dict(zip(map(str, uw), (1 / (1 + np.exp(-uw)) * (1 - 1 / (1 + np.exp(-uw)))).tolist())),
            "pass": maxabs <= 1.0 + 1e-12}


def t7_torch():
    res = {"max_abs_logpdf_diff_float64": 0.0, "max_abs_logpdf_diff_float32": 0.0}
    xs = X_GRID[X_GRID > 1e-6]
    for th in TEST_THETAS:
        if not representable(th):
            continue
        z = theta_to_latent_np(np.array([th]))[0]
        ref = eg_logpdf(xs, *th)
        for name, dt in (("float64", torch.float64), ("float32", torch.float32)):
            got = eg_logpdf_latent(torch.as_tensor(xs, dtype=dt), torch.as_tensor(z, dtype=dt)).double().numpy()
            ok = ref > -50
            res[f"max_abs_logpdf_diff_{name}"] = max(res[f"max_abs_logpdf_diff_{name}"], float(np.max(np.abs(got[ok] - ref[ok]))))
    x = torch.as_tensor(np.random.default_rng(1).gamma(5, 0.2, 50), dtype=torch.float64)
    z0 = torch.tensor([0.3, -0.5, -1.0], dtype=torch.float64, requires_grad=True)
    res["gradcheck"] = bool(torch.autograd.gradcheck(lambda v: eg_logpdf_latent(x, v).mean(), (z0,)))
    finite = []
    for zv in ([-41, -41, -8.4], [40, 3, -10], [0, 0, 10], [-5, 8, 9], [20, -20, -11.5]):
        zt = torch.tensor(zv, dtype=torch.float64, requires_grad=True)
        (-eg_logpdf_latent(x, zt).mean()).backward()
        finite.append(bool(torch.all(torch.isfinite(zt.grad))))
    res["finite_grads_extreme_latents"] = finite
    res["pass"] = res["max_abs_logpdf_diff_float64"] < 1e-9 and res["gradcheck"] and all(finite)
    return res


def t8_paper():
    rows = []
    for r in paper_table():
        th = (r["w"], r["lambda"], r["alpha"], r["beta"])
        q = r["w"] * r["lambda"]
        rows.append({"water": r["water"], "bl": r["bubble_level"], "mean": theoretical_mean(*th),
                     "si_eq4": scintillation_index_eq4(*th), "si_printed": r["si_eg"],
                     "q": q, "c": 1 / r["alpha"], "representable": 0 < q < 1})
    return {"rows": rows, "pass": all(r["representable"] for r in rows)}


def main() -> None:
    tests = {"T1_pdf_vs_eq1": t1_pdf, "T2_cdf": t2_cdf, "T3_integral": t3_integral, "T4_moments": t4_moments,
             "T5_parameterization": t5_parameterization, "T6_conditioning": t6_conditioning,
             "T7_torch": t7_torch, "T8_paper_table": t8_paper}
    results = {}
    for name, fn in tests.items():
        print(f"running {name} ...", flush=True)
        results[name] = fn()
        print(f"  pass = {results[name]['pass']}")
    out = ROOT / "outputs" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "math_validation.json").write_text(json.dumps(results, indent=2, default=float))
    lines = ["# Mathematical validation", "", "| Test | Pass |", "|---|---|"]
    lines += [f"| {k} | {v['pass']} |" for k, v in results.items()]
    (out / "math_validation.md").write_text("\n".join(lines) + "\n")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
