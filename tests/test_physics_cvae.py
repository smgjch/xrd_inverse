import numpy as np
import pytest
import torch
from xrdbench.cvae import ConditionalCVAE, CVAEConfig
from xrdbench.convnext import ModelConfig
from xrdbench.physics_cvae import JointCVAEHead, PhysicsCVAE
from xrdbench.physics_data import recover_train_nuisance


def test_joint_gradient_and_sampling():
    torch.manual_seed(73)
    head = JointCVAEHead(joint=True)
    h = torch.randn(4, 128)
    target = torch.rand(4, 7) * .9 + .05
    terms = head.elbo_terms(target, h)
    u, logq = head.mixture_vi_samples(h, 16)
    loss = (terms['recon_nll_unit'] + terms['kl']).mean() + logq.mean()
    loss.backward()
    assert u.shape == (4, 16, 7)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    assert torch.isfinite(logq).all() and (u > 0).all() and (u < 1).all()


def test_zero_feedback_matches_baseline_exactly():
    torch.manual_seed(29)
    mc = ModelConfig(dims=(8, 16), depths=(1, 1), pool_bins=4, head_dim=32, drop_path=0, dropout=0)
    base = ConditionalCVAE(mc).eval()
    model = PhysicsCVAE('rutile', 'calibrated', True, mc).eval()
    model.initialize({'state_dict': base.state_dict()})
    x = torch.randn(2, 3, 4096); md = torch.randn(2, 7)
    axes = torch.arange(1000, 1100)
    counts = torch.ones(2, len(axes)); mask = torch.ones_like(counts, dtype=torch.bool)
    nu = torch.tensor([[.3, 0., 1., .01, 0.]]).expand(2, -1)
    h = model.context(x, md, counts, mask, torch.ones(2)*300, nu, axes)
    torch.testing.assert_close(h, base.encoder(x, md), rtol=0, atol=0)
    noise = torch.randn(2, 32, 10)
    torch.testing.assert_close(model.cvae.sample_from_base(noise, h), base.cvae.sample_from_base(noise, h))


def test_density_matches_existing_2d_family():
    torch.manual_seed(2)
    old = ConditionalCVAE().cvae
    new = JointCVAEHead()
    new.load_state_dict(old.state_dict())
    h = torch.randn(3, 128); u = torch.rand(3, 2)*.9 + .05; eps = torch.randn(3, 4, 8)
    a, b = old.elbo_terms(u, h, eps), new.elbo_terms(u, h, eps)
    for key in a: torch.testing.assert_close(a[key], b[key])


def test_no_validation_or_test_nuisance_recovery():
    for split in ('val', 'test'):
        with pytest.raises(ValueError):
            recover_train_nuisance([f'rutile:{split}:00000000:hard_mixed_e100:1'])
