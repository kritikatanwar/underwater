"""Goodness-of-fit metrics and physical-validity checks.

PAPER DEFINITIONS (used for Table I; not substituted):
  MSE (Eq. 16) = (1/N) sum_i [F_e(I_i) - F(I_i)]^2
      F_e = empirical CDF of the evaluated block, F = EG CDF with the estimated theta.
      Convention: at the sorted samples I_(1) <= ... <= I_(N), F_e(I_(i)) = i/N
      (right-continuous ECDF); "(i-0.5)/N" selectable in the config.
  R^2 (Eq. 17) = 1 - SS_err / SS_tot over the M histogram bins,
      SS_err = sum (f_m,i - f_p,i)^2, SS_tot = sum (f_m,i - mean(f_m))^2,
      f_m,i = measured (normalised-histogram) density in bin i,
      f_p,i = EG density predicted for that irradiance level (bin centre).
      The paper does not state M or the bin placement; both are configurable and a
      sensitivity analysis over M is reported.

ADDITIONAL METRICS (reported separately and labelled; never mixed with the above):
  R^2 with bin-averaged prediction, KS statistic, mean NLL, histogram-PDF MSE.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from .eg_model import (eg_cdf, eg_logpdf, eg_pdf, empirical_scintillation_index, scintillation_index_eq4,
                       scintillation_index_general, theoretical_mean)


# ------------------------------ paper metrics ------------------------------- #
def mse_cdf_eq16(x: np.ndarray, theta, convention: str = "i_over_n") -> float:
    xs = np.sort(np.asarray(x, dtype=float))
    n = xs.size
    i = np.arange(1, n + 1)
    fe = i / n if convention == "i_over_n" else (i - 0.5) / n
    return float(np.mean((fe - eg_cdf(xs, *theta)) ** 2))


def histogram_density(x: np.ndarray, bins: int, bin_range: str = "data_minmax"):
    x = np.asarray(x, dtype=float)
    if bin_range != "data_minmax":
        raise ValueError(f"unsupported bin_range {bin_range!r}")
    f_m, edges = np.histogram(x, bins=bins, range=(x.min(), x.max()), density=True)
    return f_m, edges


def predicted_bin_values(theta, edges: np.ndarray, how: str = "pdf_at_center") -> np.ndarray:
    if how == "pdf_at_center":
        return eg_pdf(0.5 * (edges[:-1] + edges[1:]), *theta)
    if how == "bin_average":
        return np.diff(eg_cdf(edges, *theta)) / np.diff(edges)
    raise ValueError(how)


def r2_eq17(x: np.ndarray, theta, bins: int, bin_range: str = "data_minmax",
            how: str = "pdf_at_center") -> float:
    f_m, edges = histogram_density(x, bins, bin_range)
    f_p = predicted_bin_values(theta, edges, how)
    ss_err = np.sum((f_m - f_p) ** 2)
    ss_tot = np.sum((f_m - f_m.mean()) ** 2)
    return float(1.0 - ss_err / ss_tot)


# ------------------------------ extra metrics ------------------------------- #
def ks_statistic(x: np.ndarray, theta) -> float:
    xs = np.sort(np.asarray(x, dtype=float))
    n = xs.size
    F = eg_cdf(xs, *theta)
    return float(max(np.max(np.arange(1, n + 1) / n - F), np.max(F - np.arange(0, n) / n)))


def mean_nll(x: np.ndarray, theta) -> float:
    return float(-np.mean(eg_logpdf(x, *theta)))


def histogram_pdf_mse(x: np.ndarray, theta, bins: int) -> float:
    f_m, edges = histogram_density(x, bins)
    return float(np.mean((f_m - predicted_bin_values(theta, edges)) ** 2))


# ------------------------------ validity checks ----------------------------- #
def pdf_integral(theta) -> dict:
    """Integral of the EG PDF over [0, inf), split at the Gamma lobe so narrow lobes
    (alpha ~ 1e3-1e4) are resolved; cross-checked against the closed-form CDF."""
    w, lam, a, b = theta
    m, sd = a * b, np.sqrt(a) * b
    pts = sorted({0.0, max(0.0, m - 12 * sd), m, m + 12 * sd, 30 * lam, 30 * m + 30 * sd})
    f = lambda t: float(eg_pdf(t, *theta))
    total = 0.0
    for lo, hi in zip(pts[:-1], pts[1:]):
        if hi > lo:
            total += quad(f, lo, hi, limit=400, epsabs=1e-13, epsrel=1e-11)[0]
    total += quad(f, pts[-1], np.inf, limit=400)[0]
    return {"quad_integral": total, "cdf_at_large_x": float(eg_cdf(np.array([1e6 * max(lam, m)]), *theta)[0])}


def validity_report(theta, tol_integral: float = 1e-6, tol_mean: float = 1e-6) -> dict:
    w, lam, a, b = (float(v) for v in theta)
    finite = bool(np.all(np.isfinite([w, lam, a, b])))
    constraints = finite and 0 < w < 1 and lam > 0 and a > 0 and b > 0
    rep = {"finite": finite, "constraints_ok": bool(constraints)}
    if constraints:
        integ = pdf_integral((w, lam, a, b))
        mean = theoretical_mean(w, lam, a, b)
        rep.update({"theoretical_mean": mean, "unit_mean_error": abs(mean - 1.0),
                    "unit_mean_ok": abs(mean - 1.0) <= tol_mean, **integ,
                    "integral_ok": abs(integ["quad_integral"] - 1.0) <= tol_integral})
    return rep


# ------------------------------ full evaluation ----------------------------- #
def evaluate_estimate(x: np.ndarray, theta, ecfg: dict) -> dict:
    """All Table I quantities + labelled extras for one theta on one data block."""
    theta = tuple(float(v) for v in theta)
    out = validity_report(theta, ecfg["pdf_integral_tolerance"], ecfg["unit_mean_tolerance"])
    if not out["constraints_ok"]:
        return out
    out.update({
        "n_eval": int(np.size(x)),
        "si_measured_eq3": empirical_scintillation_index(x),
        "si_model_eq4": scintillation_index_eq4(*theta),
        "si_model_eq3_general": scintillation_index_general(*theta),
        "mse_eq16": mse_cdf_eq16(x, theta, ecfg["ecdf_convention"]),
        "r2_eq17": r2_eq17(x, theta, ecfg["r2_bins"], ecfg["r2_bin_range"], ecfg["r2_predicted_value"]),
        "extra_r2_bin_average": r2_eq17(x, theta, ecfg["r2_bins"], ecfg["r2_bin_range"], "bin_average"),
        "extra_ks": ks_statistic(x, theta),
        "extra_mean_nll": mean_nll(x, theta),
        "extra_hist_pdf_mse": histogram_pdf_mse(x, theta, ecfg["r2_bins"]),
    })
    out["si_abs_error"] = abs(out["si_model_eq4"] - out["si_measured_eq3"])
    for m in ecfg["r2_bins_sensitivity"]:
        out[f"r2_eq17_M{m}"] = r2_eq17(x, theta, m, ecfg["r2_bin_range"], ecfg["r2_predicted_value"])
    return out
