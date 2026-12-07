"""(w, q, c) parameterization of the unit-mean EG parameter manifold.

Definitions
-----------
    w = mixture weight                       in (0, 1 - eps_w)
    q = w * lambda  (exponential share of E[I]) in (0, 1)
    c = 1 / alpha   (squared CV of the Gamma component) > 0

Inverse transformation (MLP latent -> EG parameters)
----------------------------------------------------
The MLP emits an unconstrained latent vector z = (u_w, u_q, u_c) in R^3:

    w      = (1 - eps_w) * sigmoid(u_w)          eps_w = W_EPS = 1e-6
    q      = sigmoid(u_q)
    c      = exp(u_c)
    lambda = q / w
    alpha  = 1 / c
    beta   = c (1 - q) / (1 - w)

Unit-mean property (exact, by construction):
    E[I] = w lambda + (1-w) alpha beta = q + (1-w) * (1/c) * c (1-q)/(1-w) = q + (1-q) = 1.

Bijectivity: any theta with 0 < w < 1 - eps_w, lambda, alpha, beta > 0 and E[I]=1
has q = w lambda = 1 - (1-w) alpha beta in (0,1), so
z = (logit(w/(1-eps_w)), logit q, -ln alpha) exists and maps back to theta. Hence the
MLP represents every normalised EG distribution whose Gamma weight 1-w exceeds 1e-6,
and nothing else; no clipping is applied (the bound is a smooth reparameterisation).

Why eps_w (found by validation/validate_math.py, test T5): with the plain sigmoid,
w = sigmoid(u_w) rounds to exactly 1.0 in float64 for u_w > 36.7, giving an invalid
theta, and for 1-w < ~1e-15 the value 1-w recomputed from the stored w loses all
significant digits. With 1-w >= 1e-6, 1-w recomputed from w has relative error
<= 2.2e-16/1e-6 ~ 2e-10. Paper estimates (w <= 0.574) and the synthetic prior
(w <= 0.95) are far inside the bound.

Numerical conditioning
----------------------
All parameters are produced in log space (s = sigmoid(u_w)):
    ln w = ln(1-eps_w) + logsigmoid(u_w)
    ln(1-w) = ln(eps_w s + 1 - s) = logaddexp(ln eps_w + logsigmoid(u_w), logsigmoid(-u_w))
    ln q = logsigmoid(u_q),       ln(1-q) = logsigmoid(-u_q)
    ln lambda = ln q - ln w
    ln alpha  = -u_c
    ln beta   = u_c + ln(1-q) - ln(1-w)
Every partial derivative of (ln w, ln lambda, ln alpha, ln beta) w.r.t. z lies
in [-1, 1] (logsigmoid' = 1 - s in (0,1); |d ln(1-w)/du_w| = (1-eps_w) s(1-s)/(1-w) <= s),
so the log-parameter Jacobian is bounded and gradients cannot explode. Two known weak spots are documented:
  * Saturation: dw/du_w = w(1-w) -> 0 as w -> 0 or 1 (e.g. the paper's
    w ~ 1e-18 at BL = 0 corresponds to u_w ~ -41). Losses are therefore defined
    on the latent / log scale, not on w directly.
  * Non-identifiability: as w -> 0, lambda = q/w is the ratio of two vanishing
    quantities and the likelihood carries almost no information about it. A
    reported lambda when w is negligible must not be interpreted physically
    (the paper's own BL = 0 rows have the same property).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit, log_expit

LATENT_NAMES = ("logit_w", "logit_q", "log_c")
LOG_2PI = math.log(2.0 * math.pi)
W_EPS = 1e-6                                  # minimum Gamma weight 1 - w
LOG_1M_WEPS = math.log1p(-W_EPS)
LOG_WEPS = math.log(W_EPS)


# ------------------------------- NumPy -------------------------------------- #
def latent_to_theta_np(z) -> np.ndarray:
    """(B,3) latent -> (B,4) theta = (w, lambda, alpha, beta), float64."""
    z = np.atleast_2d(np.asarray(z, dtype=float))
    uw, uq, uc = z[:, 0], z[:, 1], z[:, 2]
    ls, l1ms = log_expit(uw), log_expit(-uw)
    log_w, log_1mw = LOG_1M_WEPS + ls, np.logaddexp(LOG_WEPS + ls, l1ms)
    log_q, log_1mq = log_expit(uq), log_expit(-uq)
    return np.stack([(1.0 - W_EPS) * expit(uw), np.exp(log_q - log_w), np.exp(-uc),
                     np.exp(uc + log_1mq - log_1mw)], axis=1)


def theta_to_latent_np(theta) -> np.ndarray:
    """(B,4) normalised theta -> (B,3) latent. q is taken as w*lambda."""
    t = np.atleast_2d(np.asarray(theta, dtype=float))
    w, lam, a, _ = t.T
    q = w * lam
    if np.any((q <= 0) | (q >= 1)):
        raise ValueError("w*lambda must lie in (0,1) for a unit-mean EG parameter vector.")
    if np.any((w <= 0) | (w >= 1.0 - W_EPS)):
        raise ValueError(f"w must lie in (0, 1 - {W_EPS:g}) to be representable.")
    s = w / (1.0 - W_EPS)
    return np.stack([np.log(s) - np.log1p(-s), np.log(q) - np.log1p(-q), -np.log(a)], axis=1)


def wqc_from_theta_np(theta) -> np.ndarray:
    t = np.atleast_2d(np.asarray(theta, dtype=float))
    return np.stack([t[:, 0], t[:, 0] * t[:, 1], 1.0 / t[:, 2]], axis=1)


# ------------------------------- PyTorch ------------------------------------ #
def latent_to_log_params(z: torch.Tensor) -> dict[str, torch.Tensor]:
    uw, uq, uc = z.unbind(-1)
    ls, l1ms = F.logsigmoid(uw), F.logsigmoid(-uw)
    log_w, log_1mw = LOG_1M_WEPS + ls, torch.logaddexp(LOG_WEPS + ls, l1ms)
    log_q, log_1mq = F.logsigmoid(uq), F.logsigmoid(-uq)
    return {"log_w": log_w, "log_1mw": log_1mw, "log_q": log_q, "log_1mq": log_1mq,
            "log_lambda": log_q - log_w, "log_alpha": -uc,
            "log_beta": uc + log_1mq - log_1mw}


def latent_to_theta(z: torch.Tensor) -> torch.Tensor:
    p = latent_to_log_params(z)
    return torch.stack([(1.0 - W_EPS) * torch.sigmoid(z[..., 0]), p["log_lambda"].exp(),
                        p["log_alpha"].exp(), p["log_beta"].exp()], dim=-1)


def theta_to_latent(theta: torch.Tensor) -> torch.Tensor:
    w, lam, a, _ = theta.unbind(-1)
    return torch.stack([torch.logit(w / (1.0 - W_EPS)), torch.logit(w * lam), -a.log()], dim=-1)


def stirling_remainder(a: torch.Tensor, switch: float = 10.0) -> torch.Tensor:
    """delta(a) = lnGamma(a) - [(a-1/2) ln a - a + 1/2 ln 2pi]; series for a >= switch."""
    big = a >= switch
    a_big = torch.where(big, a, torch.full_like(a, switch))
    inv = 1.0 / a_big
    inv2 = inv * inv
    series = inv * (1/12 - inv2 * (1/360 - inv2 * (1/1260 - inv2 * (1/1680 - inv2 / 1188))))
    a_small = torch.where(big, torch.ones_like(a), a)
    direct = torch.lgamma(a_small) - ((a_small - 0.5) * a_small.log() - a_small + 0.5 * LOG_2PI)
    return torch.where(big, series, direct)


def eg_logpdf_latent(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """ln f_I(x; theta(z)) of Eq. (1) for x > 0, using the same cancellation-free
    algebra as eg_model.gamma_logpdf.

    Shapes: z (B,3) with x (B,N) or (N,) [broadcast], or z (3,) with x (N,).
    """
    p = latent_to_log_params(z)
    p = {k: v.unsqueeze(-1) for k, v in p.items()}          # (B,1) or (1,)
    alpha = p["log_alpha"].exp()
    lam = p["log_lambda"].exp()
    log_mg = p["log_alpha"] + p["log_beta"]                 # ln(alpha*beta)
    log_exp = p["log_w"] - p["log_lambda"] - x / lam
    log_t = x.log() - log_mg                                # ln(I / (alpha beta)), exact in log space
    d = torch.exp(log_t) - 1.0
    # ln t - t + 1: log1p(d) - d near t = 1; ln t - d elsewhere (d rounds to -1 for t < 1e-16,
    # which made log1p(d) = -inf and the gradient NaN). Safe-where keeps both branches finite.
    near = d.abs() <= 0.5
    d_near = torch.where(near, d, torch.zeros_like(d))
    core = torch.where(near, torch.log1p(d_near) - d_near, log_t - d)
    K = 0.5 * (p["log_alpha"] - LOG_2PI) - stirling_remainder(alpha)
    log_gam = p["log_1mw"] + alpha * core - x.log() + K
    return torch.logaddexp(log_exp, log_gam)


def eg_pdf_latent(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return eg_logpdf_latent(x, z).exp()
