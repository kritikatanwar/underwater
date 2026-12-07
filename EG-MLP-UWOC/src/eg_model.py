"""Exponential-Gamma (EG) mixture model of Zedini et al. (2017), Eqs. (1)-(4).

The model itself is NOT modified. This module only provides numerically careful
evaluations of the paper's equations:

    f_I(I; theta) = w/lambda * exp(-I/lambda)
                    + (1-w) * I^(alpha-1) exp(-I/beta) / (beta^alpha Gamma(alpha))      (1)
    E[I^n]        = w lambda^n n! + (1-w) beta^n Gamma(alpha+n)/Gamma(alpha)            (2)
    sigma_I^2     = (E[I^2] - E[I]^2) / E[I]^2                                          (3)
    sigma_I^2     = 2 w lambda^2 + (1-w) alpha beta^2 (1+alpha) - 1   (if E[I] = 1)     (4)

Stable log-density of the Gamma component
-----------------------------------------
For the paper's fitted parameters (alpha ~ 5e2 .. 4e3, beta ~ 1e-4) the direct
log form (alpha-1)ln I - I/beta - lnGamma(alpha) - alpha ln beta adds and
subtracts terms of magnitude ~3e4, which loses ~4 significant digits in float64
and essentially all precision in float32. Writing m = alpha*beta (Gamma mean)
and t = I/m, the *identical* density is

    ln f_gm = alpha * (ln t - t + 1) - ln I + K(alpha),
    K(alpha) = alpha ln alpha - alpha - lnGamma(alpha)
             = 0.5 ln(alpha / 2pi) - delta(alpha),

where delta(alpha) = lnGamma(alpha) - [(alpha-1/2) ln alpha - alpha + 0.5 ln 2pi]
is the Stirling remainder (evaluated by its asymptotic series for alpha >= 10
and directly otherwise). ln t - t + 1 is evaluated as log1p(d) - d, d = t - 1.
Equality with Eq. (1) is verified to high precision against mpmath in
validation/validate_math.py.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammainc, gammaln

LOG_2PI = float(np.log(2.0 * np.pi))
STIRLING_SWITCH = 10.0
PARAM_NAMES = ("w", "lambda", "alpha", "beta")


# --------------------------------------------------------------------------- #
# Parameter checks
# --------------------------------------------------------------------------- #
def validate_parameters(w, lam, alpha, beta, *, normalized=False, atol=1e-8):
    v = np.asarray([w, lam, alpha, beta], dtype=float)
    if not np.all(np.isfinite(v)):
        raise ValueError(f"Parameters must be finite, got {v}.")
    if not (0.0 < w < 1.0 and lam > 0.0 and alpha > 0.0 and beta > 0.0):
        raise ValueError(f"Require 0<w<1, lambda>0, alpha>0, beta>0; got {v}.")
    if normalized and abs(theoretical_mean(w, lam, alpha, beta) - 1.0) > atol:
        raise ValueError("Parameters do not satisfy E[I] = w*lambda + (1-w)*alpha*beta = 1.")


# --------------------------------------------------------------------------- #
# Density
# --------------------------------------------------------------------------- #
def stirling_remainder(alpha):
    """delta(a) = lnGamma(a) - [(a-0.5) ln a - a + 0.5 ln 2pi]  (float64, vectorised)."""
    a = np.asarray(alpha, dtype=float)
    big = a >= STIRLING_SWITCH
    out = np.empty_like(a)
    ab = a[big]
    inv = 1.0 / ab
    inv2 = inv * inv
    out[big] = inv * (1/12 - inv2 * (1/360 - inv2 * (1/1260 - inv2 * (1/1680 - inv2 / 1188))))
    s = a[~big]
    out[~big] = gammaln(s) - ((s - 0.5) * np.log(s) - s + 0.5 * LOG_2PI)
    return out


def gamma_log_norm_const(alpha):
    """K(alpha) = alpha ln alpha - alpha - lnGamma(alpha), computed without cancellation."""
    a = np.asarray(alpha, dtype=float)
    return 0.5 * (np.log(a) - LOG_2PI) - stirling_remainder(a)


def exp_logpdf(x, lam):
    x = np.asarray(x, dtype=float)
    return -np.log(lam) - x / lam


def gamma_logpdf(x, alpha, beta):
    """ln of I^(alpha-1) e^(-I/beta) / (beta^alpha Gamma(alpha)), for I > 0."""
    x = np.asarray(x, dtype=float)
    log_m = np.log(alpha) + np.log(beta)
    t = np.exp(np.log(x) - log_m)                     # t = I / (alpha beta)
    d = t - 1.0
    # ln t - t + 1: near t = 1 use log1p(d) - d (no cancellation); elsewhere use
    # ln t = ln I - ln m directly, since d = t - 1 rounds to -1 when t < ~1e-16.
    near = np.abs(d) <= 0.5
    with np.errstate(divide="ignore", invalid="ignore"):
        core = np.where(near, np.log1p(np.where(near, d, 0.0)) - d, (np.log(x) - log_m) - d)
        return alpha * core - np.log(x) + gamma_log_norm_const(alpha)


def eg_logpdf(x, w, lam, alpha, beta):
    """ln f_I(I; theta) of Eq. (1) for I > 0 (returns -inf for I <= 0 except the
    alpha<1 / alpha=1 limits at I=0, handled in eg_pdf)."""
    validate_parameters(w, lam, alpha, beta)
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, -np.inf)
    pos = np.isfinite(x) & (x > 0)
    xp = x[pos]
    out[pos] = np.logaddexp(np.log(w) + exp_logpdf(xp, lam),
                            np.log1p(-w) + gamma_logpdf(xp, alpha, beta))
    return out


def eg_pdf(x, w, lam, alpha, beta):
    """f_I(I; theta) of Eq. (1); zero for I < 0, limit value at I = 0."""
    x = np.asarray(x, dtype=float)
    out = np.exp(eg_logpdf(x, w, lam, alpha, beta))
    zero = x == 0
    if np.any(zero):
        g0 = np.inf if alpha < 1 else (1.0 / beta if alpha == 1 else 0.0)
        out[zero] = w / lam + (1.0 - w) * g0
    return out


def eg_cdf(x, w, lam, alpha, beta):
    """F(x) = w (1 - e^{-x/lambda}) + (1-w) P(alpha, x/beta)   (regularised lower gamma)."""
    validate_parameters(w, lam, alpha, beta)
    x = np.asarray(x, dtype=float)
    xc = np.maximum(x, 0.0)
    y = w * (-np.expm1(-xc / lam)) + (1.0 - w) * gammainc(alpha, xc / beta)
    return np.where(x < 0, 0.0, y)


# --------------------------------------------------------------------------- #
# Moments, normalisation and scintillation index
# --------------------------------------------------------------------------- #
def raw_moment(n, w, lam, alpha, beta):
    """Eq. (2): E[I^n] = w lambda^n n! + (1-w) beta^n Gamma(alpha+n)/Gamma(alpha)."""
    validate_parameters(w, lam, alpha, beta)
    n = int(n)
    gamma_ratio = np.prod(alpha + np.arange(n))          # Gamma(a+n)/Gamma(a), exact for integer n
    return float(w * lam**n * np.prod(np.arange(1, n + 1)) + (1.0 - w) * beta**n * gamma_ratio)


def theoretical_mean(w, lam, alpha, beta):
    return float(w * lam + (1.0 - w) * alpha * beta)


def scintillation_index_general(w, lam, alpha, beta):
    """Eq. (3) evaluated from the Eq. (2) moments (valid for any E[I])."""
    m1, m2 = raw_moment(1, w, lam, alpha, beta), raw_moment(2, w, lam, alpha, beta)
    return (m2 - m1**2) / m1**2


def scintillation_index_eq4(w, lam, alpha, beta):
    """Eq. (4); only valid for normalised parameters (E[I] = 1)."""
    return float(2 * w * lam**2 + (1 - w) * alpha * beta**2 * (1 + alpha) - 1)


def empirical_scintillation_index(x):
    """Eq. (3) applied to data (population variance / squared mean)."""
    x = np.asarray(x, dtype=float)
    return float(np.var(x) / np.mean(x) ** 2)


# --------------------------------------------------------------------------- #
# Sampling (unchanged from the original implementation)
# --------------------------------------------------------------------------- #
def sample_eg(rng, n, w, lam, alpha, beta):
    validate_parameters(w, lam, alpha, beta)
    expo = rng.random(n) < w
    x = np.empty(n)
    ne = int(expo.sum())
    x[expo] = rng.exponential(scale=lam, size=ne)
    x[~expo] = rng.gamma(shape=alpha, scale=beta, size=n - ne)
    return x


def eg_nll(x, w, lam, alpha, beta):
    """Mean negative log-likelihood per observation."""
    return float(-np.mean(eg_logpdf(x, w, lam, alpha, beta)))
