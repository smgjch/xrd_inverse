from pathlib import Path
import numpy as np
import torch

from xrdbench.data import generate
from xrdbench.convnext import ModelConfig
from xrdbench.cvae import CVAEConfig, ConditionalCVAE, base_samples as cvae_base
from xrdbench.mdn import ConditionalMDN, MDNConfig, base_samples as mdn_base
from xrdbench.submission import validate_submission
from xrdbench.train_cvae import train as train_cvae
from xrdbench.train_mdn import train as train_mdn


def test_mdn_and_cvae_density_and_batch_invariance():
    torch.manual_seed(3)
    tiny = ModelConfig(dims=(8, 16), depths=(1, 1), pool_bins=4, head_dim=32, dropout=0.0, drop_path=0.0)
    mdn = ConditionalMDN(tiny, MDNConfig(components=4, hidden=32, context_dim=128))
    # Replace encoder output dim check: tiny head_dim=32 -> head[:-2] still outputs 128!
    mdn.eval()
    x = torch.rand(4, 3, 4096)
    meta = torch.zeros(4, 7)
    with torch.no_grad():
        ctx = mdn.encoder(x, meta)
        assert ctx.shape == (4, 128)
        b_full = torch.from_numpy(mdn_base([101, 102, 103, 104], 64))
        s_full = mdn.sample_from_base(b_full, x, meta)
        s_part = torch.cat([
            mdn.sample_from_base(b_full[:2], x[:2], meta[:2]),
            mdn.sample_from_base(b_full[2:], x[2:], meta[2:]),
        ], dim=0)
        np.testing.assert_allclose(s_full.numpy(), s_part.numpy(), atol=1e-6)
        outside = torch.tensor([[-0.1, 0.5], [0.5, 1.1]])
        assert torch.isneginf(mdn.log_prob(outside, x[:2], meta[:2])).all()

    cvae = ConditionalCVAE(tiny, CVAEConfig(latent_dim=4, hidden=32, context_dim=128))
    cvae.eval()
    with torch.no_grad():
        b_c = torch.from_numpy(cvae_base([101, 102, 103, 104], 64, 4))
        sc_full = cvae.sample_from_base(b_c, x, meta)
        sc_part = torch.cat([
            cvae.sample_from_base(b_c[:2], x[:2], meta[:2]),
            cvae.sample_from_base(b_c[2:], x[2:], meta[2:]),
        ], dim=0)
        np.testing.assert_allclose(sc_full.numpy(), sc_part.numpy(), atol=1e-6)
        u = torch.full((4, 2), 0.4)
        terms = cvae.elbo_terms(u, x, meta, eps_z=b_c[:, :16, :4])
        iwae = cvae.cvae.iwae_nll_unit(u, cvae.encoder(x, meta), b_c[:, :64, :4])
        assert torch.isfinite(terms["recon_nll_unit"]).all()
        assert torch.isfinite(iwae).all()


def test_end_to_end_smoke_train_and_dual_view_export(tmp_path: Path):
    smoke_root = tmp_path / "data"
    generate(smoke_root, "zno", "blind", "smoke", suite="v0.1")
    smoke_pub = smoke_root / "public"
    tiny = ModelConfig(dims=(8, 16), depths=(1, 1), pool_bins=4, head_dim=32, dropout=0.0, drop_path=0.0)
    mdn_out = tmp_path / "mdn"
    train_mdn(smoke_pub, mdn_out, device="cpu", epochs=2, batch_size=16, validate_every=1,
              model_config=tiny, mdn_config=MDNConfig(components=4, hidden=32), export_test=True)
    for sub in ("prediction_val", "prediction_test", "prediction_test_physics128"):
        res, _, _ = validate_submission(smoke_pub, mdn_out / sub)
        assert res["passed"]

    cvae_out = tmp_path / "cvae"
    train_cvae(smoke_pub, cvae_out, device="cpu", epochs=2, batch_size=16, kl_warmup_epochs=1,
               validate_every=1, model_config=tiny, cvae_config=CVAEConfig(latent_dim=4, hidden=32), export_test=True)
    for sub in ("prediction_val", "prediction_test", "prediction_test_physics128"):
        res, _, _ = validate_submission(smoke_pub, cvae_out / sub)
        assert res["passed"]
