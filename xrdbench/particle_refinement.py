"""Public-budget experimental SVGD. Finite particles are NOT iid posteriors.

Runs in logit coordinates with the correct uniform-box Jacobian and a fixed
initial affine preconditioner. Blind variables jointly include nuisance in
prior-CDF coordinates. No truth/hidden-nuisance argument is accepted.
"""
import math
import torch
from torch.nn import functional as F


def stein_field(particles, score, bandwidth=None, kernel_type='joint'):
    """RBF SVGD with source-particle kernel gradient (repulsion sign tested)."""
    delta = particles[:, :, None] - particles[:, None, :]
    dist2 = delta.square().sum(-1)
    n = particles.shape[1]
    if kernel_type == 'block_product' and particles.shape[-1] == 7:
        distances = [delta[..., :2].square().sum(-1), delta[..., 2:].square().sum(-1)]
        widths = [(d.detach().flatten(1).median(-1).values / math.log(n+1)).clamp_min(1e-4)
                  for d in distances]
        kernel = torch.exp(-sum(d / h[:,None,None] for d,h in zip(distances,widths)))
        inv_width = torch.cat([h[:,None].reciprocal().expand(-1,d) for h,d in zip(widths,(2,5))],-1)
        repulsive = 2*(particles*kernel.sum(-1,keepdim=True)-kernel@particles)*inv_width[:,None]
        return (kernel@score+repulsive)/n
    if kernel_type not in ('joint','block_product'):
        raise ValueError('Unknown SVGD kernel')
    if bandwidth is None:
        bandwidth = dist2.detach().flatten(1).median(-1).values / math.log(n + 1)
    bandwidth = bandwidth.clamp_min(1e-4)
    kernel = torch.exp(-dist2 / bandwidth[:, None, None])
    attractive = kernel @ score
    repulsive = 2 * (particles * kernel.sum(-1, keepdim=True) - kernel @ particles) / bandwidth[:, None, None]
    return (attractive + repulsive) / n


def refine(op, initial, counts, mask, exposure, nuisance=None, *, axis=None,
           steps=10, step_size=.03, repulsion=True, max_chunk=128,
           kernel_type='joint', schedule='constant', hard=True):
    if initial.ndim != 3 or initial.shape[-1] not in (2, 7):
        raise ValueError('Expected [B,S,2/7] initial particles')
    if steps < 0 or step_size <= 0:
        raise ValueError('Invalid refinement budget')
    if schedule not in ('constant','inverse_sqrt_10'):
        raise ValueError('Unknown step schedule')
    logit = torch.logit(initial.detach().clamp(1e-6, 1-1e-6))
    center = logit.mean(1, keepdim=True)
    scale = logit.std(1, keepdim=True, unbiased=False).clamp(.05, 3.)
    w = (logit-center)/scale
    accumulator = torch.zeros_like(w)
    n = initial.shape[1]
    history = []
    for iteration in range(steps):
        score_chunks = []; nll_chunks = []
        with torch.enable_grad():
            for start in range(0, n, max_chunk):
                leaf = w[:, start:start+max_chunk].detach().requires_grad_()
                t = center + scale * leaf
                u = t.sigmoid()
                nll = op.unit_nll(u, counts[:,None], mask[:,None], exposure[:,None],
                                  None if nuisance is None else nuisance[:,None], axis=axis, hard=hard)
                # Prior density is 1 in unit coords; pi(t) adds du/dt.
                jac = -(F.softplus(t)+F.softplus(-t)).sum(-1)
                score = torch.autograd.grad((-nll+jac).sum(), leaf)[0]
                if not torch.isfinite(score).all(): raise FloatingPointError('Nonfinite physical score')
                score_chunks.append(score.detach()); nll_chunks.append(nll.detach())
        score = torch.cat(score_chunks,1)
        direction = stein_field(w,score,kernel_type=kernel_type) if repulsion else score
        accumulator = .9 * accumulator + .1 * direction.square()
        rate = step_size / math.sqrt(1+iteration/10) if schedule=='inverse_sqrt_10' else step_size
        w = (w + rate * direction / (accumulator.sqrt()+1e-8)).detach()
        history.append(torch.cat(nll_chunks,1).mean(1).cpu().tolist())
    result = (center+scale*w).sigmoid()
    return result, dict(steps=steps, particles=n, forward_samples_per_observation=steps*n,
                        kernel='RBF median distance in fixed whitened logit coordinates',
                        optimizer='RMS-normalized Stein field, decay 0.9',
                        step_size=step_size, repulsion=repulsion, mean_nll_history=history,
                        kernel_type=kernel_type,schedule=schedule,nuisance_prior='v2' if hard else 'v1',
                        iid=False, certified_posterior=False)


def snis(log_target, log_proposal, uniforms):
    """Density-correct resampling utility; requires supplied evaluable q.

    This does NOT turn a continuous-latent cVAE MC log-density into exact q.
    Conditional on the proposal pool resampling draws are independent from an
    empirical approximation; shared-pool dependence and finite-M bias remain.
    """
    if log_target.shape != log_proposal.shape or not torch.isfinite(log_proposal).all():
        raise ValueError('Finite matching proposal log density required')
    weights = (log_target-log_proposal).softmax(-1)
    if not torch.isfinite(weights).all(): raise FloatingPointError('Invalid importance weights')
    cdf = weights.cumsum(-1); cdf[..., -1] = 1.
    indices = torch.searchsorted(cdf.contiguous(), uniforms.contiguous())
    ess = weights.square().sum(-1).reciprocal()
    return indices, dict(ess=ess, max_weight=weights.amax(-1))
