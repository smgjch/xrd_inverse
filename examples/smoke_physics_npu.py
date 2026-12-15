"""Fail-fast accelerator gate before any full continuation fits."""
import argparse
import time
import numpy as np
import torch
from xrdbench.convnext import set_device, synchronize
from xrdbench.physics_cvae import JointCVAEHead
from xrdbench.torch_physics import TorchXRD, nuisance_from_unit
from xrdbench.physics_data import hard_axis
from xrdbench.io import write_json

p = argparse.ArgumentParser(); p.add_argument('--device', default='npu:0'); p.add_argument('--output', required=True)
a = p.parse_args(); torch.set_num_threads(4); torch.manual_seed(13); device = set_device(a.device)
results = []
for task in ('rutile','zno'):
    op = TorchXRD(task).float().to(device); ref = TorchXRD(task)
    axes = torch.tensor(hard_axis(task), device=device)
    u_cpu = torch.rand(8, 16, 7) * .8 + .1
    u = u_cpu.to(device).requires_grad_()
    nu = nuisance_from_unit(u[..., 2:]); exposure = torch.full((8,1), 300., device=device)
    mu = op(op.lower + u[..., :2]*(op.upper-op.lower), nu, exposure, op.axis[axes])
    refu = u_cpu.detach().double()
    truth = ref(ref.lower + refu[..., :2]*(ref.upper-ref.lower), nuisance_from_unit(refu[...,2:]),
                torch.full((8,1),300.,dtype=torch.float64), ref.axis[axes.cpu()])
    error = (mu.cpu().double()-truth).abs()
    torch.testing.assert_close(mu.cpu().double(), truth, atol=1e-3, rtol=2e-3)
    loss = (mu - truth.to(device).float() * mu.log()).sum()
    loss.backward(); assert torch.isfinite(u.grad).all()
    head = JointCVAEHead(joint=True).to(device); h = torch.randn(8,128,device=device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4)
    started = time.perf_counter()
    for _ in range(3):
        optimizer.zero_grad(); joint, logq = head.mixture_vi_samples(h,16)
        nll = op.unit_nll(joint, truth.to(device).float(), torch.ones_like(mu,dtype=torch.bool), exposure, axis=op.axis[axes])
        objective = (nll+logq).mean(); objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
    synchronize(device)
    results.append(dict(task=task, max_abs_counts_error=error.max().item(),
                        loss=objective.item(), gradient_norm=norm.item(), three_steps_seconds=time.perf_counter()-started))
write_json(a.output, dict(passed=True, device=a.device, results=results))
print(results, flush=True)
