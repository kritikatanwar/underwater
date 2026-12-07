"""Loss functions.

Supervised (Approach A, synthetic labels only)
  L_param  = (1/3) sum_j ((z_hat_j - z_j) / s_j)^2
             on the latent coordinates z = (logit w, logit q, ln c). These are the
             coordinates the network actually outputs; the four natural parameters are
             a deterministic function of them (lambda = q/w, alpha = 1/c,
             beta = c(1-q)/(1-w)), so there are 3 free coordinates, not 4. Working in
             logit/log space avoids the saturation of w near 0 (paper: w ~ 1e-18)
             and the 4-decade span of alpha. Scales s_j: training-set std.
  L_PDF    = (1/M) sum_i [ f_I(I_i; theta_hat) - f_I(I_i; theta) ]^2 on a fixed grid
  L        = L_param + gamma * L_PDF

  A natural-space version of the requested 4-parameter loss is also provided
  (`natural_parameter_loss`) for reporting / comparison of loss scales.

Self-supervised (Approach B, no labels)
  L_NLL    = -(1/N) sum_i ln f_I(I_i; theta_hat)     (EG likelihood of observed data)
"""

from __future__ import annotations

import numpy as np
import torch

from .parameterization import eg_logpdf_latent, latent_to_theta


def latent_parameter_loss(z_hat: torch.Tensor, z: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return torch.mean(((z_hat - z) / scale) ** 2)


def natural_parameter_loss(z_hat: torch.Tensor, z: torch.Tensor, scale4: torch.Tensor) -> torch.Tensor:
    """(1/4) sum_j ((theta_hat_j - theta_j)/s_j)^2 in (w, lambda, alpha, beta); diagnostic only:
    dominated by alpha (spans 0.3..3e4) unless scales are chosen carefully."""
    return torch.mean(((latent_to_theta(z_hat) - latent_to_theta(z)) / scale4) ** 2)


def pdf_grid(pcfg: dict, dtype=torch.float64) -> torch.Tensor:
    g1 = np.geomspace(pcfg["grid_log"]["start"], pcfg["grid_log"]["stop"], pcfg["grid_log"]["points"])
    g2 = np.linspace(pcfg["grid_mid"]["start"], pcfg["grid_mid"]["stop"], pcfg["grid_mid"]["points"])
    g3 = np.linspace(pcfg["grid_high"]["start"], pcfg["grid_high"]["stop"], pcfg["grid_high"]["points"])
    return torch.as_tensor(np.unique(np.concatenate([g1, g2, g3])), dtype=dtype)


def pdf_reconstruction_loss(z_hat: torch.Tensor, z: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    f_hat = eg_logpdf_latent(grid, z_hat).exp()
    f = eg_logpdf_latent(grid, z).exp()
    return torch.mean((f_hat - f) ** 2)


def supervised_loss(z_hat, z, scale, kind: str, gamma: float, grid) -> tuple[torch.Tensor, dict]:
    lp = latent_parameter_loss(z_hat, z, scale)
    if kind == "param":
        return lp, {"param": lp.detach(), "pdf": torch.zeros(())}
    if kind == "hybrid":
        lpdf = pdf_reconstruction_loss(z_hat, z, grid)
        return lp + gamma * lpdf, {"param": lp.detach(), "pdf": lpdf.detach()}
    raise ValueError(f"unknown loss kind {kind!r}")


def nll_loss(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Mean negative EG log-likelihood of observations x (N,) for one latent z (3,) or (1,3)."""
    return -eg_logpdf_latent(x, z.reshape(-1)).mean()
