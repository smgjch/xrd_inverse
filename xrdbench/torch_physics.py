"""Analytic, piecewise-differentiable PXRD in pure torch (no learned surrogate).

Fixed shell coefficients are exported offline. Atomic scattering factors,
Lorentz polarization, intensity normalization, and Gaussian kernels remain
parameter dependent. Gradients are local derivatives away from the simulator's
reflection cutoffs/merges and max-intensity ties, not derivatives of a smooth
approximation to these discrete conventions.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import torch
from torch import nn
from .protocol import AXIS, HARD_PRIOR, BLIND_PRIOR, WAVELENGTH, NUISANCE_NAMES


def nuisance_from_unit(unit, hard=True):
    prior = HARD_PRIOR if hard else BLIND_PRIOR
    values = []
    for j, key in enumerate(NUISANCE_NAMES):
        spec = prior[key]
        lo, hi = spec['range']
        if spec['distribution'] == 'log_uniform':
            values.append((math.log(lo) + unit[..., j] * math.log(hi / lo)).exp())
        else:
            values.append(lo + unit[..., j] * (hi - lo))
    return torch.stack(values, -1)


def nuisance_to_unit(nu, hard=True):
    prior = HARD_PRIOR if hard else BLIND_PRIOR
    values = []
    for j, key in enumerate(NUISANCE_NAMES):
        spec = prior[key]
        lo, hi = spec['range']
        if spec['distribution'] == 'log_uniform':
            values.append((nu[..., j].log() - math.log(lo)) / math.log(hi / lo))
        else:
            values.append((nu[..., j] - lo) / (hi - lo))
    return torch.stack(values, -1)


class TorchXRD(nn.Module):
    def __init__(self, task, dtype=torch.float64):
        super().__init__()
        data = json.loads((Path(__file__).parent / 'assets' / f'{task}_shells.json').read_text())
        self.task = task
        for name in ('zs', 'coeffs', 'qa', 'qc', 'A', 'B', 'D', 'lower', 'upper'):
            self.register_buffer(name, torch.tensor(data[name], dtype=dtype))
        self.register_buffer('axis', torch.tensor(AXIS, dtype=dtype))
        self.min_r, self.max_r = data['min_r'], data['max_r']
        self.tol_tt, self.tol_int = data['tol_tt'], data['tol_int']
        self.step = float(AXIS[1] - AXIS[0])

    def peaks(self, theta):
        """theta [...,2] -> centers and normalized shell intensities [...,M]."""
        g = (self.qa / theta[..., 0:1].square() + self.qc / theta[..., 1:2].square()).sqrt()
        valid = (g >= self.min_r) & (g <= self.max_r)
        g = torch.where(valid, g, (self.min_r + self.max_r) / 2)
        sin_t = 0.5 * WAVELENGTH * g
        bragg = torch.asin(sin_t)
        tt = (360 / math.pi) * bragg
        s2 = (0.5 * g).square()
        fs = self.zs - 41.78214 * s2[..., None] * (
            self.coeffs[..., 0] * torch.exp(-s2[..., None, None] * self.coeffs[..., 1])
        ).sum(-1)
        f0, f1 = fs.unbind(-1)
        mod_f2 = self.A * f0.square() + self.B * f1.square() + self.D * f0 * f1
        lp = (1 + torch.cos(2 * bragg).square()) / (sin_t.square() * torch.cos(bragg))
        raw = torch.where(valid, mod_f2 * lp, 0.)
        tt, order = tt.sort(-1)
        raw = raw.gather(-1, order)
        # Merge coincident shells before max normalization, matching pymatgen.
        n = tt.shape[-1]
        idx = torch.arange(n, device=tt.device)
        near = (tt[..., :, None] - tt[..., None, :]).abs() < self.tol_tt
        earlier = idx[None, :] <= idx[:, None]
        dest = torch.where(near & earlier, idx, n).min(-1).values
        merged = torch.zeros_like(raw).scatter_add(-1, dest, raw)
        intensity = merged / merged.amax(-1, keepdim=True).clamp_min(1e-30)
        intensity = torch.where(100 * intensity > self.tol_int, intensity, 0.)
        return tt, intensity

    def forward(self, theta, nuisance, exposure, axis=None):
        """Broadcast leading dimensions; only the last axis is the spectral axis."""
        tt, intensity = self.peaks(theta)
        axis = self.axis if axis is None else axis
        width, shift, scale, b0, b1 = nuisance.unbind(-1)
        sigma = width / (2 * math.sqrt(2 * math.log(2)))
        delta = axis[..., :, None] - tt[..., None, :] - shift[..., None, None]
        kernel = torch.exp(-0.5 * (delta / sigma[..., None, None]).square())
        kernel = kernel / (sigma[..., None, None] * math.sqrt(2 * math.pi))
        density = scale[..., None] * (kernel * intensity[..., None, :]).sum(-1)
        density = density + b0[..., None] * (1 + b1[..., None] * (axis - 50) / 40)
        return (exposure[..., None] * self.step * density).clamp_min(1e-12)

    def unit_nll(self, unit, counts, mask, exposure, nuisance=None, axis=None, hard=True):
        """Uniform-prior coordinates: blind 7D, calibrated 2D plus public nu.

        NLL is a SUM over visible bins. No per-bin or exposure temperature.
        Counts/mask/nu/exposure must have broadcast-compatible leading axes.
        """
        theta = self.lower + unit[..., :2] * (self.upper - self.lower)
        if nuisance is None:
            if unit.shape[-1] != 7:
                raise ValueError('Blind physics requires joint theta/nuisance samples')
            nuisance = nuisance_from_unit(unit[..., 2:], hard)
        mu = self(theta, nuisance, exposure, axis=axis)
        # where masks counts too, so masked invalid values cannot poison gradients.
        y = torch.where(mask, counts, 0.)
        return torch.where(mask, mu - y * mu.log(), 0.).sum(-1)
