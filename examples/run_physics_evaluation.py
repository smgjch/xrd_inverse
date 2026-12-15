"""Frozen accelerator evaluation; resumes completed outputs, never selects on test."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch

from examples.evaluate_physics_exploration import evaluate_p1, evaluate_p2
from xrdbench.convnext import set_device
from xrdbench.io import manifest, read_json, write_json
from xrdbench.submission import run
from xrdbench.torch_physics import TorchXRD, nuisance_from_unit
from xrdbench.physics_data import hard_axis
from xrdbench.particle_refinement import refine


def device_gate(device, root):
    records = []
    for task in ('rutile', 'zno'):
        cpu = TorchXRD(task, dtype=torch.float32)
        axes = hard_axis(task)
        rng = np.random.default_rng(195)
        for dim in (2, 7):
            initial = torch.from_numpy(rng.uniform(.25, .75, (1, 32, dim)).astype('float32'))
            nu = nuisance_from_unit(torch.full((1, 5), .5)) if dim == 2 else None
            truth = torch.full((1, 7), .5)
            mu = cpu(cpu.lower + truth[:, :2]*(cpu.upper-cpu.lower),
                     nuisance_from_unit(truth[:, 2:]), torch.tensor([300.]), axis=cpu.axis[axes])
            y = torch.from_numpy(rng.poisson(mu.numpy()).astype('float32'))
            mask = torch.ones_like(y, dtype=torch.bool)
            exposure = torch.tensor([300.])
            expected, _ = refine(cpu, initial, y, mask, exposure, nu, axis=cpu.axis[axes], steps=5)
            op = TorchXRD(task, dtype=torch.float32).to(device)
            actual, _ = refine(op, initial.to(device), y.to(device), mask.to(device), exposure.to(device),
                               None if nu is None else nu.to(device), axis=op.axis[torch.tensor(axes, device=device)], steps=5)
            error = float((actual.cpu()-expected).abs().max())
            assert np.isfinite(error) and error < .002, (task, dim, error)
            records.append(dict(task=task, dimensions=dim, max_unit_error=error))
    write_json(root/'debug'/'particle_device_gate.json', dict(device=str(device), records=records))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nas', required=True)
    p.add_argument('--device', default='npu:0')
    a = p.parse_args()
    torch.set_num_threads(4)
    os.environ['XRD_BENCH_DEVICE'] = a.device
    device = set_device(a.device)
    nas = Path(a.nas); root = nas/'cvae_physics_20261204'
    device_gate(device, root)
    plan = dict(step_size=.03, steps=[5, 10], particles=256, topk_pool=2560,
                methods=['mdn', 'nsf', 'cvae', 'p1'], test_view='physics128 v2, 128 structures',
                selection='step size predeclared; no step-size sweep or test selection',
                iid=False, protocol_changed=False)
    frozen = root/'p2_frozen_plan.json'
    if frozen.exists(): assert read_json(frozen) == plan
    else: write_json(frozen, plan)
    for task in ('rutile', 'zno'):
        for track in ('calibrated', 'blind'):
            data = nas/'benchmark_v0.2_pilot'/'data'/task/track/'v0.1+v0.2'
            public, private = data/'public', data/'private'
            out = root/'evaluation'/task/track; runs = root/'runs'/task/track
            selected = evaluate_p1(public, private, out/'p1', runs, device)
            dest = root/'official_p1'/task/track
            if not (dest/'manifest.json').exists():
                meta = dict(method_name='Joint-cVAE-Physics-'+selected,
                            training_dataset_id=manifest(public)['dataset_id'],
                            training_suite='union baseline + v2-only continuation',
                            training_seed=0, unique_train_structures=5000, extra_simulations=0,
                            external_pretraining=False, postprocessing='none', hardware=a.device,
                            blind_train_nuisance_supervision=True,
                            selection='full v2 validation ES, fixed before test',
                            public_design_routing='v2 uses continuation; other designs use frozen initial cVAE')
                run(public, dest, 'xrdbench.physics_cvae:Adapter', 'posterior',
                    checkpoint=runs/selected/'best.pt', metadata=meta, view='physics128')
            evaluate_p2(public, private, out/'p2_step0.03', runs, nas, device, selected, step_size=.03)
    write_json(root/'evaluation_complete.json', dict(device=a.device, configs=4, p1_variants=6,
                                                    p2_methods=4, p2_modes=5))


if __name__ == '__main__': main()
