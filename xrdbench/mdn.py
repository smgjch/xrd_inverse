"""Conditional bounded full-covariance MDN sharing the ConvNeXt1D encoder.

Defines a normalized K-component correlated logistic-normal mixture density on
the unit prior box [0, 1]^2 via the exact logit bijection, with no post-hoc
clipping or unnormalized truncation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .convnext import (ConvNeXtRegressor, ModelConfig, features, set_device,
                       synchronize, validate_context)


@dataclass(frozen=True)
class MDNConfig:
    components: int = 8
    hidden: int = 128
    context_dim: int = 128
    min_scale: float = 1e-3
    max_corr: float = 0.98


def unit_to_logit(unit, eps: float = 1e-6):
    safe = unit.clamp(eps, 1.0 - eps)
    logit = torch.log(safe) - torch.log1p(-safe)
    # Exact log |det d(logit)/d(unit)| = -sum log(u * (1 - u))
    log_abs_det = -(torch.log(safe) + torch.log1p(-safe)).sum(dim=-1)
    return logit, log_abs_det


class BoundedFullCovMDN(nn.Module):
    def __init__(self, config: MDNConfig = MDNConfig()):
        super().__init__()
        if config.components < 1 or not (0.0 < config.max_corr < 1.0) or config.min_scale <= 0:
            raise ValueError("Invalid MDN configuration")
        self.config = config
        self.net = nn.Sequential(
            nn.Linear(config.context_dim, config.hidden),
            nn.SiLU(),
            nn.Linear(config.hidden, config.hidden),
            nn.SiLU(),
            nn.Linear(config.hidden, config.components * 6),
        )
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            bias = torch.zeros(config.components, 6)
            if config.components > 1:
                angles = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / config.components), config.components)
                bias[:, 1] = 0.35 * torch.cos(angles)
                bias[:, 2] = 0.35 * torch.sin(angles)
            bias[:, 3:5] = 0.5
            self.net[-1].bias.copy_(bias.reshape(-1))

    def parameters_from_context(self, context: torch.Tensor):
        raw = self.net(context).reshape(context.shape[0], self.config.components, 6)
        log_pi = F.log_softmax(raw[..., 0], dim=-1)
        mu = raw[..., 1:3]
        scale = self.config.min_scale + F.softplus(raw[..., 3:5])
        rho = self.config.max_corr * torch.tanh(raw[..., 5])
        return log_pi, mu, scale, rho

    def log_prob(self, unit: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        valid = ((unit > 0.0) & (unit < 1.0) & torch.isfinite(unit)).all(dim=-1)
        safe_unit = torch.where(valid.unsqueeze(-1), unit, torch.full_like(unit, 0.5))
        t, log_jac = unit_to_logit(safe_unit)
        log_pi, mu, scale, rho = self.parameters_from_context(context)
        if t.ndim == 2:
            residual = (t[:, None, :] - mu) / scale
            log_jac_term = log_jac
        elif t.ndim == 3:
            residual = (t[:, :, None, :] - mu[:, None, :, :]) / scale[:, None, :, :]
            log_pi = log_pi[:, None, :]
            scale = scale[:, None, :, :]
            rho = rho[:, None, :]
            log_jac_term = log_jac
        else:
            raise ValueError("unit must have shape [B, 2] or [B, S, 2]")
        r0, r1 = residual[..., 0], residual[..., 1]
        one_minus_rho2 = (1.0 - rho.square()).clamp_min(1e-6)
        quad = (r0.square() + r1.square() - 2.0 * rho * r0 * r1) / one_minus_rho2
        comp_log_prob = (
            -0.5 * quad
            - torch.log(scale).sum(dim=-1)
            - 0.5 * torch.log(one_minus_rho2)
            - math.log(2.0 * math.pi)
        )
        total = torch.logsumexp(log_pi + comp_log_prob, dim=-1) + log_jac_term
        return torch.where(valid, total, torch.full_like(total, -float("inf")))

    def sample_from_base(self, base: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if base.ndim != 3 or base.shape[-1] != 3:
            raise ValueError("base must have shape [B, S, 3]: (u_cat, z0, z1)")
        log_pi, mu, scale, rho = self.parameters_from_context(context)
        probs = log_pi.exp()
        cdf = probs.cumsum(dim=-1)
        u_cat = base[..., 0].clamp(0.0, 1.0 - 1e-7)
        comp = (u_cat.unsqueeze(-1) >= cdf[:, None, :-1]).sum(dim=-1).clamp(0, self.config.components - 1)
        idx2 = comp.unsqueeze(-1).expand(-1, -1, 2)
        mu_sel = mu.gather(1, idx2)
        scale_sel = scale.gather(1, idx2)
        rho_sel = rho.gather(1, comp)
        z0, z1 = base[..., 1], base[..., 2]
        corr_z1 = rho_sel * z0 + (1.0 - rho_sel.square()).clamp_min(1e-6).sqrt() * z1
        t = mu_sel + scale_sel * torch.stack((z0, corr_z1), dim=-1)
        return torch.sigmoid(t.clamp(-40.0, 40.0))


class ConditionalMDN(nn.Module):
    def __init__(self, model_config: ModelConfig = ModelConfig(), mdn_config: MDNConfig = MDNConfig()):
        super().__init__()
        if model_config.output_dim != 2 or mdn_config.context_dim != 128:
            raise ValueError("ConditionalMDN supports the two-parameter rutile/ZnO tasks")
        self.encoder = ConvNeXtRegressor(model_config)
        self.encoder.head = nn.Sequential(*list(self.encoder.head.children())[:-2])
        self.mdn = BoundedFullCovMDN(mdn_config)

    def log_prob(self, unit: torch.Tensor, spectrum: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        return self.mdn.log_prob(unit, self.encoder(spectrum, metadata))

    def sample_from_base(self, base: torch.Tensor, spectrum: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        return self.mdn.sample_from_base(base, self.encoder(spectrum, metadata))


def base_samples(seeds, n_samples: int) -> np.ndarray:
    if n_samples < 1:
        raise ValueError("A positive number of posterior samples is required")
    out = []
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        u_cat = rng.random((n_samples, 1), dtype=np.float32)
        eps = rng.standard_normal((n_samples, 2), dtype=np.float32)
        out.append(np.concatenate((u_cat, eps), axis=-1))
    return np.stack(out, axis=0)


class Adapter:
    def __init__(self, context, checkpoint):
        self.context = context
        self.device = set_device(os.environ.get("XRD_BENCH_DEVICE", "cpu"))
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("model_kind") != "conditional_bounded_mdn":
            raise ValueError("Not a conditional MDN checkpoint")
        validate_context(context, saved)
        self.model = ConditionalMDN(ModelConfig(**saved["model_config"]), MDNConfig(**saved["mdn_config"]))
        self.model.load_state_dict(saved["state_dict"])
        self.model.to(self.device).eval()

    def synchronize(self):
        synchronize(self.device)

    @torch.inference_mode()
    def predict(self, batch, n_samples, seeds):
        spectrum, metadata = features(batch)
        base = torch.from_numpy(base_samples(seeds, n_samples)).to(self.device)
        unit = self.model.sample_from_base(
            base,
            torch.from_numpy(spectrum).to(self.device),
            torch.from_numpy(metadata).to(self.device),
        ).cpu().numpy()
        if not np.isfinite(unit).all() or (unit < -1e-6).any() or (unit > 1.0 + 1e-6).any():
            raise FloatingPointError("Invalid MDN posterior samples")
        return {"samples": self.context.lower + unit * (self.context.upper - self.context.lower)}
