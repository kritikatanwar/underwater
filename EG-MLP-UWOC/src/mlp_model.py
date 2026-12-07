"""Feedforward MLP estimating EG parameters through the (w, q, c) parameterisation.

Architecture (baseline requested):  input -> 128 ReLU -> 64 ReLU -> 32 ReLU -> 3 latent
Latent z = (u_w, u_q, u_c) -> (w, q, c) -> (w, lambda, alpha, beta) via
src/parameterization.py; every output satisfies 0<w<1, lambda, alpha, beta > 0
and w*lambda + (1-w)*alpha*beta = 1 exactly, with no clipping.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .parameterization import latent_to_theta
from .preprocess import StandardScaler

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


@dataclass
class MLPConfig:
    input_dim: int
    hidden_dims: list[int] = field(default_factory=lambda: [128, 64, 32])
    activation: str = "relu"
    dropout: float = 0.0
    representation: str = "histogram"


class EGParameterMLP(nn.Module):
    def __init__(self, config: MLPConfig):
        super().__init__()
        self.config = config
        layers, d = [], config.input_dim
        for h in config.hidden_dims:
            layers += [nn.Linear(d, h), ACTIVATIONS[config.activation]()]
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
            d = h
        layers.append(nn.Linear(d, 3))
        self.net = nn.Sequential(*layers)

    def init_output_bias(self, latent_mean: np.ndarray) -> None:
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.as_tensor(latent_mean, dtype=self.net[-1].bias.dtype))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Returns the latent vector z = (logit w, logit q, ln c)."""
        if features.ndim != 2 or features.shape[1] != self.config.input_dim:
            raise ValueError(f"expected (batch, {self.config.input_dim}) input, got {tuple(features.shape)}")
        return self.net(features)

    def predict_theta(self, features: torch.Tensor) -> torch.Tensor:
        return latent_to_theta(self.forward(features))


# ------------------------------- persistence -------------------------------- #
def save_checkpoint(path: Path, model: EGParameterMLP, scaler: StandardScaler,
                    latent_scale: np.ndarray, extra: dict | None = None) -> None:
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "model.pt")
    (path / "model_config.json").write_text(json.dumps(asdict(model.config), indent=2))
    scaler.save(path / "feature_scaler.json")
    (path / "latent_scale.json").write_text(json.dumps({"latent_scale": np.asarray(latent_scale).tolist()}))
    if extra:
        (path / "checkpoint_info.json").write_text(json.dumps(extra, indent=2, default=str))


def load_checkpoint(path: Path, dtype=torch.float64, device="cpu"):
    cfg = MLPConfig(**json.loads((path / "model_config.json").read_text()))
    model = EGParameterMLP(cfg).to(dtype=dtype, device=device)
    model.load_state_dict(torch.load(path / "model.pt", map_location=device))
    model.eval()
    scaler = StandardScaler.load(path / "feature_scaler.json")
    return model, scaler


@torch.no_grad()
def predict_theta_np(model: EGParameterMLP, scaler: StandardScaler, features: np.ndarray,
                     dtype=torch.float64) -> tuple[np.ndarray, np.ndarray]:
    """Features (raw, unscaled) -> (theta (B,4), latent (B,3)) as float64 numpy."""
    x = torch.as_tensor(scaler.transform(features), dtype=dtype)
    z = model(x)
    return latent_to_theta(z).double().numpy(), z.double().numpy()
