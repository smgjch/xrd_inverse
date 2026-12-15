"""Conditional VAE sharing the ConvNeXt1D encoder (frozen lambda_phys=0 baseline).

Implements the exact variational family planned for Step 2 / Step 4:
  L = -E_{q_phi(z|theta,y)} log p_eta(theta|z,y) + beta * KL(q_phi(z|theta,y) || p_psi(z|y))
with a conditional Gaussian prior p_psi(z|y), recognition network q_phi(z|theta,y),
and correlated bounded logistic-normal decoder p_eta(theta|z,y) on [0, 1]^2.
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
from .mdn import unit_to_logit


@dataclass(frozen=True)
class CVAEConfig:
    latent_dim: int = 8
    hidden: int = 128
    context_dim: int = 128
    min_scale: float = 1e-3
    max_corr: float = 0.98
    train_mc_samples: int = 4


class BoundedCVAEHead(nn.Module):
    def __init__(self, config: CVAEConfig = CVAEConfig()):
        super().__init__()
        if config.latent_dim < 1 or not (0.0 < config.max_corr < 1.0) or config.min_scale <= 0:
            raise ValueError("Invalid cVAE configuration")
        self.config = config
        d_lat = config.latent_dim
        self.prior_net = nn.Sequential(
            nn.Linear(config.context_dim, config.hidden),
            nn.SiLU(),
            nn.Linear(config.hidden, config.hidden),
            nn.SiLU(),
            nn.Linear(config.hidden, 2 * d_lat),
        )
        nn.init.zeros_(self.prior_net[-1].weight)
        nn.init.zeros_(self.prior_net[-1].bias)

        self.recognition_net = nn.Sequential(
            nn.Linear(config.context_dim + 4, config.hidden),
            nn.SiLU(),
            nn.Linear(config.hidden, config.hidden),
            nn.SiLU(),
            nn.Linear(config.hidden, 2 * d_lat),
        )

        self.decoder_net = nn.Sequential(
            nn.Linear(config.context_dim + d_lat, config.hidden),
            nn.SiLU(),
            nn.Linear(config.hidden, config.hidden),
            nn.SiLU(),
            nn.Linear(config.hidden, 5),
        )
        with torch.no_grad():
            self.decoder_net[-1].bias[2:4] = 0.5

    def prior_params(self, context: torch.Tensor):
        mu, log_std = self.prior_net(context).chunk(2, dim=-1)
        return mu, log_std.clamp(-4.0, 2.0)

    def recognition_params(self, unit: torch.Tensor, context: torch.Tensor):
        safe = unit.clamp(1e-6, 1.0 - 1e-6)
        t = torch.log(safe) - torch.log1p(-safe)
        inp = torch.cat((context, safe, 0.25 * t), dim=-1)
        mu, log_std = self.recognition_net(inp).chunk(2, dim=-1)
        return mu, log_std.clamp(-5.0, 2.0)

    def decode_params(self, context: torch.Tensor, z: torch.Tensor):
        if z.ndim == 3 and context.ndim == 2:
            context = context[:, None, :].expand(-1, z.shape[1], -1)
        raw = self.decoder_net(torch.cat((context, z), dim=-1))
        mu = raw[..., 0:2]
        scale = self.config.min_scale + F.softplus(raw[..., 2:4])
        rho = self.config.max_corr * torch.tanh(raw[..., 4])
        return mu, scale, rho

    def decoder_log_prob_logit(self, t: torch.Tensor, log_jac: torch.Tensor,
                               context: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        mu, scale, rho = self.decode_params(context, z)
        if t.ndim == 2 and mu.ndim == 3:
            t_exp = t[:, None, :]
            jac_exp = log_jac[:, None]
        else:
            t_exp = t
            jac_exp = log_jac
        residual = (t_exp - mu) / scale
        r0, r1 = residual[..., 0], residual[..., 1]
        one_minus_rho2 = (1.0 - rho.square()).clamp_min(1e-6)
        quad = (r0.square() + r1.square() - 2.0 * rho * r0 * r1) / one_minus_rho2
        log_p_t = (
            -0.5 * quad
            - torch.log(scale).sum(dim=-1)
            - 0.5 * torch.log(one_minus_rho2)
            - math.log(2.0 * math.pi)
        )
        return log_p_t + jac_exp

    def elbo_terms(self, unit: torch.Tensor, context: torch.Tensor, eps_z: torch.Tensor | None = None):
        t, log_jac = unit_to_logit(unit)
        p_mu, p_log_std = self.prior_params(context)
        q_mu, q_log_std = self.recognition_params(unit, context)
        if eps_z is None:
            eps_z = torch.randn(
                (unit.shape[0], self.config.train_mc_samples, self.config.latent_dim),
                device=unit.device, dtype=unit.dtype,
            )
        z = q_mu[:, None, :] + q_log_std[:, None, :].exp() * eps_z
        log_p_u = self.decoder_log_prob_logit(t, log_jac, context, z)
        recon_nll_unit = -log_p_u.mean(dim=1)
        var_ratio = torch.exp(2.0 * (q_log_std - p_log_std))
        mean_diff2 = (q_mu - p_mu).square() / torch.exp(2.0 * p_log_std)
        kl = 0.5 * (var_ratio + mean_diff2 - 1.0 + 2.0 * (p_log_std - q_log_std)).sum(dim=-1)
        return {"recon_nll_unit": recon_nll_unit, "kl": kl}

    def iwae_nll_unit(self, unit: torch.Tensor, context: torch.Tensor, base_z: torch.Tensor) -> torch.Tensor:
        t, log_jac = unit_to_logit(unit)
        p_mu, p_log_std = self.prior_params(context)
        z = p_mu[:, None, :] + p_log_std[:, None, :].exp() * base_z
        log_p_u = self.decoder_log_prob_logit(t, log_jac, context, z)
        return -(torch.logsumexp(log_p_u, dim=1) - math.log(base_z.shape[1]))

    def sample_from_base(self, base: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        d_lat = self.config.latent_dim
        if base.ndim != 3 or base.shape[-1] != d_lat + 2:
            raise ValueError(f"base must have shape [B, S, {d_lat + 2}]")
        p_mu, p_log_std = self.prior_params(context)
        eps_z = base[..., :d_lat]
        eps_y = base[..., d_lat:]
        z = p_mu[:, None, :] + p_log_std[:, None, :].exp() * eps_z
        mu, scale, rho = self.decode_params(context, z)
        z0, z1 = eps_y[..., 0], eps_y[..., 1]
        corr_z1 = rho * z0 + (1.0 - rho.square()).clamp_min(1e-6).sqrt() * z1
        t = mu + scale * torch.stack((z0, corr_z1), dim=-1)
        return torch.sigmoid(t.clamp(-40.0, 40.0))


class ConditionalCVAE(nn.Module):
    def __init__(self, model_config: ModelConfig = ModelConfig(), cvae_config: CVAEConfig = CVAEConfig()):
        super().__init__()
        if model_config.output_dim != 2 or cvae_config.context_dim != 128:
            raise ValueError("ConditionalCVAE supports the two-parameter rutile/ZnO tasks")
        self.encoder = ConvNeXtRegressor(model_config)
        self.encoder.head = nn.Sequential(*list(self.encoder.head.children())[:-2])
        self.cvae = BoundedCVAEHead(cvae_config)

    def elbo_terms(self, unit: torch.Tensor, spectrum: torch.Tensor, metadata: torch.Tensor,
                   eps_z: torch.Tensor | None = None):
        return self.cvae.elbo_terms(unit, self.encoder(spectrum, metadata), eps_z=eps_z)

    def sample_from_base(self, base: torch.Tensor, spectrum: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        return self.cvae.sample_from_base(base, self.encoder(spectrum, metadata))


def base_samples(seeds, n_samples: int, latent_dim: int = 8) -> np.ndarray:
    if n_samples < 1:
        raise ValueError("A positive number of posterior samples is required")
    return np.stack([
        np.random.default_rng(int(seed)).standard_normal((n_samples, latent_dim + 2), dtype=np.float32)
        for seed in seeds
    ], axis=0)


class Adapter:
    def __init__(self, context, checkpoint):
        self.context = context
        self.device = set_device(os.environ.get("XRD_BENCH_DEVICE", "cpu"))
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("model_kind") != "conditional_bounded_cvae":
            raise ValueError("Not a conditional cVAE checkpoint")
        validate_context(context, saved)
        self.cvae_config = CVAEConfig(**saved["cvae_config"])
        self.model = ConditionalCVAE(ModelConfig(**saved["model_config"]), self.cvae_config)
        self.model.load_state_dict(saved["state_dict"])
        self.model.to(self.device).eval()

    def synchronize(self):
        synchronize(self.device)

    @torch.inference_mode()
    def predict(self, batch, n_samples, seeds):
        spectrum, metadata = features(batch)
        base = torch.from_numpy(base_samples(seeds, n_samples, self.cvae_config.latent_dim)).to(self.device)
        unit = self.model.sample_from_base(
            base,
            torch.from_numpy(spectrum).to(self.device),
            torch.from_numpy(metadata).to(self.device),
        ).cpu().numpy()
        if not np.isfinite(unit).all() or (unit < -1e-6).any() or (unit > 1.0 + 1e-6).any():
            raise FloatingPointError("Invalid cVAE posterior samples")
        return {"samples": self.context.lower + unit * (self.context.upper - self.context.lower)}
