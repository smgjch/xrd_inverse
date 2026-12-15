"""Gradient probes on training data, preserving every training RNG stream."""
from contextlib import contextmanager
import numpy as np
import torch
from .torch_physics import nuisance_to_unit


@contextmanager
def preserved_rng(device, seed):
    cpu = torch.get_rng_state()
    extra = None
    backend = getattr(torch, device.type, None)
    if device.type in ('npu', 'cuda'):
        extra = backend.get_rng_state(device)
    try:
        torch.manual_seed(seed)
        if extra is not None:
            backend.manual_seed_all(seed)
        yield
    finally:
        torch.set_rng_state(cpu)
        if extra is not None:
            backend.set_rng_state(extra, device)


def gradient_probe(model, batch, axes, weight, epoch, components=(16, 64)):
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    x, md, theta, counts, mask, exposure, nu = [v.to(device) for v in batch]
    target = torch.cat((theta, nuisance_to_unit(nu)), -1) if model.cvae.dim == 7 else theta
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    result = []
    try:
        for count in components:
            with preserved_rng(device, 84123):
                h = model.context(x, md, counts, mask, exposure, nu, axes)
                terms = model.cvae.elbo_terms(target, h)
                elbo = (terms['recon_nll_unit'] + terms['kl']).mean()
                u, logq = model.cvae.mixture_vi_samples(h, count)
                nll = model.physics.unit_nll(u, counts[:, None], mask[:, None], exposure[:, None],
                    nu[:, None] if model.track == 'calibrated' else None, model.physics.axis[axes]).mean()
                coefficient = weight * min(1., epoch / 5)
                losses = dict(elbo=elbo, weighted_nll=coefficient*nll,
                              weighted_entropy=coefficient*logq.mean())
                gradients = {}
                for key, loss in losses.items():
                    gradients[key] = torch.autograd.grad(loss, [p for _, p in parameters],
                                                        retain_graph=True, allow_unused=True)
                groups = {'all': lambda n: True, 'encoder': lambda n: n.startswith('encoder.'),
                          'theta_decoder': lambda n: n.startswith('cvae.decoder_net.'),
                          'nuisance_decoder': lambda n: n.startswith('cvae.nuisance_net.')}
                statistics = {}
                for group, include in groups.items():
                    vectors = {}
                    for key, gs in gradients.items():
                        parts = [(torch.zeros_like(p) if g is None else g).detach().cpu().numpy().ravel()
                                 for (name, p), g in zip(parameters, gs) if include(name)]
                        vectors[key] = np.concatenate(parts).astype(np.float64) if parts else np.zeros(1)
                    norms = {key: float(np.linalg.norm(v)) for key, v in vectors.items()}
                    cosines = {}
                    keys = list(vectors)
                    for i, left in enumerate(keys):
                        for right in keys[i+1:]:
                            denom = norms[left] * norms[right]
                            cosines[left+'__'+right] = (float(vectors[left]@vectors[right]/denom)
                                                       if denom > 0 else None)
                    statistics[group] = dict(norms=norms, cosine=cosines,
                        nll_to_elbo=norms['weighted_nll']/max(norms['elbo'], 1e-30),
                        entropy_to_nll=norms['weighted_entropy']/max(norms['weighted_nll'], 1e-30))
                result.append(dict(epoch=epoch, components=count, coefficient=coefficient,
                    losses={k:float(v.detach()) for k,v in losses.items()}, groups=statistics,
                    visible_bins=mask.sum(-1).cpu().tolist(), training_probe=True,
                    probe_location='end of corrected continuation epoch; both L values at the same weights'))
    finally:
        model.train(was_training)
    return result
