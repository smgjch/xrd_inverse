"""Smoke check for shared-encoder ConvNeXt-MDN8 and ConvNeXt-cVAE on CPU or Ascend910B2."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from xrdbench.convnext import ModelConfig, set_device, synchronize
from xrdbench.cvae import CVAEConfig, ConditionalCVAE, base_samples as cvae_base
from xrdbench.io import write_json
from xrdbench.mdn import ConditionalMDN, MDNConfig, base_samples as mdn_base


def quadrature_unit_box(log_density_fn, grid_n: int = 200) -> float:
    step = 1.0 / grid_n
    pts = (torch.arange(grid_n, dtype=torch.float32) + 0.5) * step
    gx, gy = torch.meshgrid(pts, pts, indexing="ij")
    grid = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
    log_p = log_density_fn(grid)
    return float(torch.exp(log_p).sum().item() * (step * step))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    np.random.seed(0)
    device = set_device(args.device)

    x = torch.rand((args.batch_size, 3, 4096), device=device)
    metadata = torch.zeros((args.batch_size, 7), device=device)
    target = 0.2 + 0.6 * torch.rand((args.batch_size, 2), device=device)

    # 1. MDN smoke
    mdn = ConditionalMDN(ModelConfig(dropout=0.0, drop_path=0.0), MDNConfig()).to(device)
    opt_mdn = torch.optim.AdamW(mdn.parameters(), lr=3e-4)
    mdn_losses = []
    for _ in range(8):
        synchronize(device)
        opt_mdn.zero_grad(set_to_none=True)
        loss = -mdn.log_prob(target, x, metadata).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdn.parameters(), 5.0, error_if_nonfinite=True)
        opt_mdn.step()
        synchronize(device)
        mdn_losses.append(float(loss.item()))
    mdn.eval()
    with torch.inference_mode():
        ctx = mdn.encoder(x[:2], metadata[:2])
        b_mdn = torch.from_numpy(mdn_base([11, 22], 256)).to(device)
        t0 = time.perf_counter()
        s_mdn = mdn.mdn.sample_from_base(b_mdn, ctx)
        synchronize(device)
        mdn_sample_sec = time.perf_counter() - t0
        ctx_cpu = ctx[:1].cpu()
        mdn_cpu = ConditionalMDN(ModelConfig(dropout=0.0, drop_path=0.0), MDNConfig())
        mdn_cpu.load_state_dict({k: v.cpu() for k, v in mdn.state_dict().items()})
        mdn_cpu.eval()
        integral_mdn = quadrature_unit_box(lambda g: mdn_cpu.mdn.log_prob(g[None, :, :], ctx_cpu).squeeze(0))

    # 2. cVAE smoke
    cvae = ConditionalCVAE(ModelConfig(dropout=0.0, drop_path=0.0), CVAEConfig()).to(device)
    opt_cvae = torch.optim.AdamW(cvae.parameters(), lr=3e-4)
    cvae_losses = []
    for step in range(1, 9):
        synchronize(device)
        opt_cvae.zero_grad(set_to_none=True)
        terms = cvae.elbo_terms(target, x, metadata)
        loss = (terms["recon_nll_unit"] + min(1.0, step / 4.0) * terms["kl"]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cvae.parameters(), 5.0, error_if_nonfinite=True)
        opt_cvae.step()
        synchronize(device)
        cvae_losses.append(float(loss.item()))
    cvae.eval()
    with torch.inference_mode():
        ctx_c = cvae.encoder(x[:2], metadata[:2])
        b_cvae = torch.from_numpy(cvae_base([11, 22], 256, 8)).to(device)
        t0 = time.perf_counter()
        s_cvae = cvae.cvae.sample_from_base(b_cvae, ctx_c)
        iwae = cvae.cvae.iwae_nll_unit(target[:2], ctx_c, b_cvae[:, :64, :8])
        synchronize(device)
        cvae_sample_sec = time.perf_counter() - t0

    support_ok = bool(((s_mdn >= 0) & (s_mdn <= 1)).all().item() and ((s_cvae >= 0) & (s_cvae <= 1)).all().item())
    if (not np.isfinite(mdn_losses).all() or not np.isfinite(cvae_losses).all()
            or not support_ok or abs(integral_mdn - 1.0) > 5e-3 or not torch.isfinite(iwae).all().item()):
        raise RuntimeError(
            f"Fair baseline smoke failed: mdn_losses={mdn_losses}, cvae_losses={cvae_losses}, "
            f"integral_mdn={integral_mdn}, support_ok={support_ok}"
        )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "passed": True,
        "device": str(device),
        "hardware": torch.npu.get_device_name(0) if str(device).startswith("npu") else "CPU",
        "torch": str(torch.__version__),
        "encoder_parameters": sum(p.numel() for p in mdn.encoder.parameters()),
        "mdn_parameters": sum(p.numel() for p in mdn.parameters()),
        "cvae_parameters": sum(p.numel() for p in cvae.parameters()),
        "mdn_losses": mdn_losses,
        "cvae_losses": cvae_losses,
        "mdn_unit_box_integral": integral_mdn,
        "mdn_sample_seconds": mdn_sample_sec,
        "cvae_sample_seconds": cvae_sample_sec,
        "support_ok": support_ok,
    }
    write_json(out / "smoke.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
