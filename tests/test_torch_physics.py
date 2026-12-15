import numpy as np
import pytest
import torch
from xrdbench.physics import expected_counts, poisson_nll
from xrdbench.protocol import task_spec, AXIS
from xrdbench.torch_physics import TorchXRD, nuisance_from_unit, nuisance_to_unit


@pytest.mark.parametrize('task', ['rutile', 'zno'])
def test_reference_counts_and_likelihood(task):
    op = TorchXRD(task)
    rng = np.random.default_rng(715)
    spec = task_spec(task)
    lo, hi = np.array(spec['lower']), np.array(spec['upper'])
    theta = np.concatenate((rng.uniform(lo, hi, (20, 2)),
                            [[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], [hi[0], hi[1]]]))
    nu = nuisance_from_unit(torch.tensor(rng.uniform(0, 1, (len(theta), 5)))).numpy()
    exp = rng.choice([100., 300., 1000., 100000.], len(theta))
    actual = op(torch.tensor(theta), torch.tensor(nu), torch.tensor(exp)).detach().numpy()
    for i in range(len(theta)):
        ref = expected_counts(task, theta[i], nu[i], exp[i])
        np.testing.assert_allclose(actual[i], ref, rtol=3e-9, atol=1e-9)
        mask = rng.random(4096) > .5
        counts = rng.poisson(ref)
        unit = torch.tensor((theta[i] - lo) / (hi - lo))
        val = op.unit_nll(unit, torch.tensor(counts), torch.tensor(mask),
                          torch.tensor(exp[i]), torch.tensor(nu[i])).item()
        assert np.isclose(val, poisson_nll(counts, ref, mask), rtol=1e-10, atol=1e-7)


@pytest.mark.parametrize('task', ['rutile', 'zno'])
def test_seven_dim_gradient_against_independent_reference(task):
    op = TorchXRD(task)
    unit = torch.tensor([.43, .57, .41, .35, .55, .45, .62], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor((AXIS >= 33) & (AXIS <= 57))
    exposure = torch.tensor(300., dtype=torch.float64)
    truth = unit.detach().numpy()
    lo, width = op.lower.numpy(), (op.upper - op.lower).numpy()
    def ref(u):
        nu = nuisance_from_unit(torch.tensor(u[2:])).numpy()
        return expected_counts(task, lo + u[:2] * width, nu, 300.)
    counts = np.random.default_rng(39).poisson(ref(truth))
    loss = op.unit_nll(unit, torch.tensor(counts), mask, exposure)
    grad = torch.autograd.grad(loss, unit)[0].numpy()
    numerical = []
    for j in range(7):
        delta = np.eye(7)[j] * 1e-5
        numerical.append((poisson_nll(counts, ref(truth + delta), mask.numpy()) -
                          poisson_nll(counts, ref(truth - delta), mask.numpy())) / 2e-5)
    np.testing.assert_allclose(grad, numerical, rtol=2e-4, atol=2e-4)
    missing = op.unit_nll(unit, torch.full((4096,), float('nan')), torch.zeros_like(mask), exposure)
    assert missing.item() == 0
    assert torch.equal(torch.autograd.grad(missing, unit)[0], torch.zeros_like(unit))


def test_nuisance_prior_bijection():
    u = torch.rand(30, 5, dtype=torch.float64)
    for hard in [True, False]:
        torch.testing.assert_close(nuisance_to_unit(nuisance_from_unit(u, hard), hard), u)
