import torch
from xrdbench.particle_refinement import stein_field, snis


def test_repulsion_points_outward():
    x = torch.tensor([[[-1.], [1.]]], dtype=torch.float64)
    field = stein_field(x, torch.zeros_like(x), torch.tensor([2.]))
    assert field[0,0,0] < 0 < field[0,1,0]
    torch.testing.assert_close(field.sum(1), torch.zeros(1,1,dtype=x.dtype))


def test_stein_field_gaussian_equilibrium_large_sample():
    torch.manual_seed(491)
    x = torch.randn(1, 1000, 2, dtype=torch.float64)
    field = stein_field(x, -x)
    assert field.abs().mean() < .02
    shifted = x + 2
    drift = stein_field(shifted, -shifted).mean((0,1))
    assert (drift < -.1).all()


def test_snis_divides_proposal_and_reports_ess():
    # The target equals proposal: uniform weights even if likelihood is peaked.
    logp = torch.tensor([[0., -4., -20., -3.]])
    idx, diag = snis(logp, logp, torch.tensor([[.1,.3,.6,.9]]))
    assert idx.tolist() == [[0,1,2,3]]
    assert diag['ess'].item() == 4
