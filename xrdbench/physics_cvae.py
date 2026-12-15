"""Joint cVAE, residual conditioning and finite-mixture entropy VI.

The finite latent mixture q_L has an EXACT evaluable density conditional on its
L prior latent draws. E KL(q_L||p) upper-bounds KL(q||p); this is an explicit
approximation to continuous-latent cVAE reverse KL, not an exact marginal ELBO.
No likelihood-only term is described as Bayes-correct training.
"""
from __future__ import annotations
import math
import os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .cvae import BoundedCVAEHead, CVAEConfig, ConditionalCVAE
from .convnext import ModelConfig
from .mdn import unit_to_logit
from .torch_physics import TorchXRD, nuisance_from_unit


class JointCVAEHead(BoundedCVAEHead):
    """2D correlated theta + conditional 5D diagonal nu, sharing 8D latent.

    Marginal dependencies between theta and nu arise through z. Conditional
    block covariance is a declared family restriction, not an independence
    assumption about the physical posterior.
    """
    def __init__(self, config=CVAEConfig(), joint=False):
        super().__init__(config)
        self.dim = 7 if joint else 2
        if joint:
            self.recognition_net[0] = nn.Linear(config.context_dim + 14, config.hidden)
            self.nuisance_net = nn.Sequential(
                nn.Linear(config.context_dim + config.latent_dim, config.hidden), nn.SiLU(),
                nn.Linear(config.hidden, config.hidden), nn.SiLU(), nn.Linear(config.hidden, 10))

    def all_params(self, context, z):
        mu, scale, rho = self.decode_params(context, z)
        if self.dim == 7:
            h = context[:, None, :].expand(-1, z.shape[1], -1)
            raw = self.nuisance_net(torch.cat((h, z), -1))
            mu = torch.cat((mu, raw[..., :5]), -1)
            scale = torch.cat((scale, self.config.min_scale + F.softplus(raw[..., 5:])), -1)
        return mu, scale, rho

    @staticmethod
    def log_normal(t, mu, scale, rho):
        r = (t - mu) / scale
        den = (1 - rho.square()).clamp_min(1e-6)
        quad = (r[..., 0].square() + r[..., 1].square() - 2 * rho * r[..., 0] * r[..., 1]) / den
        quad = quad + r[..., 2:].square().sum(-1)
        return -0.5 * quad - scale.log().sum(-1) - 0.5 * den.log() - 0.5 * t.shape[-1] * math.log(2 * math.pi)

    def decoder_log_prob_logit(self, t, log_jac, context, z):
        mu, scale, rho = self.all_params(context, z)
        if t.ndim == 2:
            t, log_jac = t[:, None, :], log_jac[:, None]
        return self.log_normal(t, mu, scale, rho) + log_jac

    def sample_from_base(self, base, context):
        d = self.config.latent_dim
        if base.shape[-1] != d + self.dim:
            raise ValueError('Incorrect base dimension')
        pm, ps = self.prior_params(context)
        z = pm[:, None] + ps[:, None].exp() * base[..., :d]
        mu, scale, rho = self.all_params(context, z)
        eps = base[..., d:]
        eps = torch.cat((eps[..., :1],
                         (rho * eps[..., 0] + (1 - rho.square()).sqrt() * eps[..., 1])[..., None],
                         eps[..., 2:]), -1)
        return (mu + scale * eps).sigmoid()

    def mixture_vi_samples(self, context, components=16):
        """Stratified one draw/component, exact mixture log q_L at each draw.

        Computing in logit coordinates avoids clipped Jacobians in sharp tails.
        Entropy and likelihood have the SAME coefficient in the VI objective.
        """
        pm, ps = self.prior_params(context)
        z = pm[:, None] + ps[:, None].exp() * torch.randn(
            len(context), components, self.config.latent_dim, device=context.device)
        mu, scale, rho = self.all_params(context, z)
        eps = torch.randn_like(mu)
        corr = rho * eps[..., 0] + (1 - rho.square()).sqrt() * eps[..., 1]
        eps = torch.cat((eps[..., :1], corr[..., None], eps[..., 2:]), -1)
        t = mu + scale * eps
        log_q = torch.logsumexp(self.log_normal(
            t[:, :, None], mu[:, None], scale[:, None], rho[:, None]), -1) - math.log(components)
        log_q = log_q + (F.softplus(t) + F.softplus(-t)).sum(-1)
        return t.sigmoid(), log_q


class PhysicsCVAE(nn.Module):
    def __init__(self, task, track, feedback=False, model_config=ModelConfig(), cvae_config=CVAEConfig(), joint=None):
        super().__init__()
        self.task, self.track, self.feedback = task, track, feedback
        base = ConditionalCVAE(model_config, cvae_config)
        self.encoder = base.encoder
        self.cvae = JointCVAEHead(cvae_config, joint=(track == 'blind' if joint is None else joint))
        self.physics = TorchXRD(task, dtype=torch.float32)
        # A frozen copy of the common starting model supplies the initial guess.
        self.initial = ConditionalCVAE(model_config, cvae_config)
        for p in self.initial.parameters():
            p.requires_grad_(False)
        self.feedback_stem = nn.Conv1d(2, model_config.dims[0], 9, stride=4, padding=4, bias=False)
        nn.init.zeros_(self.feedback_stem.weight)

    def initialize(self, saved):
        self.initial.load_state_dict(saved['state_dict'])
        self.encoder.load_state_dict(self.initial.encoder.state_dict())
        old = self.initial.cvae.state_dict()
        new = self.cvae.state_dict()
        for name, value in old.items():
            if value.shape == new[name].shape:
                new[name] = value
        if self.cvae.dim == 7:
            w = new['recognition_net.0.weight']
            w.zero_()
            w[:, :130] = old['recognition_net.0.weight'][:, :130]
            w[:, 135:137] = old['recognition_net.0.weight'][:, 130:132]
        self.cvae.load_state_dict(new)

    def context(self, spectrum, metadata, counts, mask, exposure, nuisance, axis_indices):
        if not self.feedback:
            return self.encoder(spectrum, metadata)
        self.initial.eval()
        with torch.no_grad():
            h0 = self.initial.encoder(spectrum, metadata)
            z0, _ = self.initial.cvae.prior_params(h0)
            mean, _, _ = self.initial.cvae.decode_params(h0, z0)
            theta0 = self.physics.lower + mean.sigmoid() * (self.physics.upper - self.physics.lower)
            # Blind initialization uses the PUBLIC prior center; never hidden nu.
            nu0 = nuisance if self.track == 'calibrated' else nuisance_from_unit(torch.full(
                (len(counts), 5), 0.5, device=counts.device))
            mu0 = self.physics(theta0, nu0, exposure, self.physics.axis[axis_indices])
            denom = torch.log1p(exposure[:, None])
            expected = mask * torch.log1p(mu0) / denom
            residual = mask * (torch.log1p(counts) - torch.log1p(mu0)) / denom
            channels = torch.zeros(len(counts), 2, 4096, device=counts.device)
            channels[:, :, axis_indices] = torch.stack((expected, residual), 1)
        # Extra channels are added before the existing stem LayerNorm. A zero
        # feedback stem exactly reproduces the baseline encoder at initialization.
        enc = self.encoder
        x = enc.stem[1](enc.stem[0](spectrum) + self.feedback_stem(channels))
        x = enc.pool(enc.norm(enc.stages(x))).flatten(1)
        return enc.head(torch.cat((x, enc.metadata(metadata)), 1))


def load_model(path, device='cpu'):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['model_kind'] != 'physics_joint_cvae':
        raise ValueError('Not a PhysicsCVAE checkpoint')
    model = PhysicsCVAE(saved['task'], saved['track'], saved['feedback'],
                        ModelConfig(**saved['model_config']), CVAEConfig(**saved['cvae_config']),
                        joint=saved.get('joint'))
    model.load_state_dict(saved['state_dict'])
    return model.to(device).eval(), saved


class Adapter:
    """Raw posterior from the trained model; marginalizes joint nu by discarding.

    Continuation is v2-only. Non-v2 observations retain the frozen initial cVAE
    exactly; this is a declared public-design switch, not an OOD/prior fallback.
    """
    def __init__(self, context, checkpoint):
        from .convnext import set_device
        self.context = context
        self.device = set_device(os.environ.get('XRD_BENCH_DEVICE','cpu'))
        self.model, saved = load_model(checkpoint, self.device)
        if saved['dataset_id'] != context.dataset_id or saved['task'] != context.task or saved['track'] != context.track:
            raise ValueError('Checkpoint/context mismatch')

    def synchronize(self):
        from .convnext import synchronize
        synchronize(self.device)

    @torch.no_grad()
    def predict_joint(self, batch, n_samples, seeds):
        from .convnext import features
        from .physics_data import hard_axis, hard_selection
        x, md = features(batch)
        x = torch.from_numpy(x).to(self.device); md = torch.from_numpy(md).to(self.device)
        dim = self.model.cvae.dim; latent = self.model.cvae.config.latent_dim
        base = np.stack([np.random.default_rng(int(s)).standard_normal((n_samples,latent+dim),dtype=np.float32) for s in seeds])
        axes_np = hard_axis(self.context.task); axes = torch.tensor(axes_np,device=self.device)
        counts = torch.tensor(batch.counts[:,axes_np].astype(np.float32),device=self.device)
        mask = torch.tensor(batch.mask[:,axes_np],device=self.device)
        exposure = torch.tensor(batch.exposure.astype(np.float32),device=self.device)
        nu = torch.tensor(np.nan_to_num(batch.nuisance,nan=0.).astype(np.float32),device=self.device)
        h = self.model.context(x,md,counts,mask,exposure,nu,axes)
        out = self.model.cvae.sample_from_base(torch.from_numpy(base).to(self.device),h)
        return out

    @torch.no_grad()
    def predict(self, batch, n_samples, seeds):
        from .api import ObservationBatch
        from .convnext import features
        from .cvae import base_samples
        from .physics_data import hard_selection
        hard = hard_selection(self.context.task,batch.mask,batch.exposure)
        result = np.empty((len(seeds),n_samples,2),dtype=np.float32)
        for select, is_hard in ((hard,True),(~hard,False)):
            if not select.any(): continue
            sub = ObservationBatch(**{k:getattr(batch,k)[select] for k in batch.__dataclass_fields__})
            if is_hard:
                samples = self.predict_joint(sub,n_samples,seeds[select])[...,:2]
            else:
                x,md = features(sub)
                base = torch.from_numpy(base_samples(seeds[select],n_samples,self.model.cvae.config.latent_dim)).to(self.device)
                samples = self.model.initial.sample_from_base(base,torch.from_numpy(x).to(self.device),torch.from_numpy(md).to(self.device))
            result[select] = samples.cpu().numpy()
        return {'samples':self.context.lower + result*(self.context.upper-self.context.lower)}
