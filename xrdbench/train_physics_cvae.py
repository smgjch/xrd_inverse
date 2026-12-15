"""Matched v2 continuation ablations from the frozen fair-startline cVAE."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .convnext import ModelConfig, set_device, synchronize
from .cvae import CVAEConfig
from .physics_cvae import PhysicsCVAE
from .physics_data import load_v2
from .torch_physics import nuisance_to_unit
from .train_nsf import sample_energy
from .train_convnext import source_hash
from .io import write_json, file_hash, manifest


@torch.no_grad()
def validate(model, loader, device, axes):
    model.eval()
    sums = np.zeros(4)
    n = 0
    for x, md, theta, counts, mask, exposure, nu, base in loader:
        x, md, theta, counts, mask, exposure, nu, base = [
            t.to(device) for t in (x, md, theta, counts, mask, exposure, nu, base)]
        h = model.context(x, md, counts, mask, exposure, nu, axes)
        samples = model.cvae.sample_from_base(base, h)[..., :2]
        ordered = samples.sort(1).values
        point = (ordered[:, 127] + ordered[:, 128]) / 2
        lo = .25 * ordered[:, 12] + .75 * ordered[:, 13]
        hi = .75 * ordered[:, 242] + .25 * ordered[:, 243]
        vals = [sample_energy(samples, theta).sum(),
                ((theta >= lo) & (theta <= hi)).float().mean(-1).sum(),
                (hi - lo).mean(-1).sum(), (point - theta).abs().mean(-1).sum()]
        sums += np.array([v.item() for v in vals]); n += len(theta)
    return dict(zip(('es', 'coverage90', 'width90', 'normalized_mae'), (sums / n).tolist()))


def train(public, initial, output, device='npu:0', feedback=False, weight=0., objective='vi',
          epochs=30, batch_size=128, learning_rate=5e-5, seed=0, components=16,
          physics_batch=16, max_seconds=3600, validate_every=5, joint=None,
          diagnostic_epochs=()):
    if weight < 0 or objective not in ('vi', 'naive'):
        raise ValueError('Invalid physical objective')
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4); torch.manual_seed(seed); np.random.seed(seed)
    dev = set_device(device)
    if dev.type == 'npu':
        torch.npu.manual_seed_all(seed)
    meta = manifest(public); task = meta['config']['task']['task']; track = meta['config']['track']
    tr, tg, tids, axes_np = load_v2(public, 'train')
    va, vg, vids, _ = load_v2(public, 'val')
    if tg & vg:
        raise ValueError('Structure leakage')
    axes = torch.tensor(axes_np, device=dev)
    saved = torch.load(initial, map_location='cpu', weights_only=True)
    if saved['dataset_id'] != meta['dataset_id']:
        raise ValueError('Initial checkpoint dataset mismatch')
    mc, cc = ModelConfig(**saved['model_config']), CVAEConfig(**saved['cvae_config'])
    model = PhysicsCVAE(task, track, feedback, mc, cc, joint=joint).to(dev)
    model.initialize(saved)
    if track == 'blind' and model.cvae.dim == 2 and weight:
        raise ValueError('Blind physical loss requires a joint nuisance proposal')
    # Dropout/drop-path RNG is reset after construction for matched ablations.
    torch.manual_seed(seed)
    dim = model.cvae.dim
    base = np.random.default_rng(37191 + seed).standard_normal((len(va), 256, cc.latent_dim + dim), dtype=np.float32)
    vl = DataLoader(TensorDataset(*va.tensors, torch.from_numpy(base)), batch_size=batch_size)
    tl = DataLoader(tr, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate, weight_decay=1e-4)
    method = dict(task=task, track=track, feedback=feedback, weight=weight, objective=objective,
                  joint=dim == 7, diagnostic_epochs=list(diagnostic_epochs),
                  epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed,
                  components=components, physics_batch=physics_batch, training_dataset_id=meta['dataset_id'],
                  train_observations=len(tr), validation_observations=len(va), train_structures=len(tg),
                  initial_checkpoint_sha256=file_hash(initial), code_sha256=source_hash(),
                  training_regime='v0.2 subset of frozen union; matched continuation from 100-epoch baseline',
                  nuisance_supervision=('recovered train-only simulator draws' if dim == 7 else 'none'),
                  physical_objective='E_qL[NLL + log qL] in uniform prior coordinates' if objective == 'vi' else 'E_q[NLL], deliberate negative control',
                  entropy_approximation='exact entropy integrand of random finite latent mixture; MC expectation',
                  prior='uniform 2D/7D unit box; scale dimension uses log-uniform CDF transform',
                  selection='minimum full v2 validation ES, 256 fixed draws; no test selection',
                  extra_simulations=0, test_labels_read=False, max_seconds=max_seconds,
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    write_json(output / 'method.json', method)
    write_json(output / 'environment.json', dict(torch=str(torch.__version__), numpy=np.__version__, device=device))
    started = time.perf_counter(); history = []; best = float('inf'); calls = 0; probes = []
    probe_indices = np.random.default_rng(91734).choice(len(tr), min(16,len(tr)), replace=False)
    probe_batch = tuple(v[probe_indices] for v in tr.tensors)
    initial_val = validate(model, vl, dev, axes)
    print(dict(event='ready', task=task, track=track, feedback=feedback, weight=weight, **initial_val), flush=True)
    for epoch in range(1, epochs + 1):
        model.train(); agg = np.zeros(4); seen = 0
        lr = learning_rate * (.1 + .9 * (1 + math.cos(math.pi * (epoch - 1) / epochs)) / 2)
        for g in opt.param_groups: g['lr'] = lr
        for x, md, theta, counts, mask, exposure, nu in tl:
            x, md, theta, counts, mask, exposure, nu = [t.to(dev) for t in (x, md, theta, counts, mask, exposure, nu)]
            target = torch.cat((theta, nuisance_to_unit(nu)), -1) if dim == 7 else theta
            h = model.context(x, md, counts, mask, exposure, nu, axes)
            terms = model.cvae.elbo_terms(target, h)
            supervised = (terms['recon_nll_unit'] + terms['kl']).mean()
            physical = supervised.new_zeros(()); nq = physical; nl = physical
            if weight:
                # Uniform random sub-batch yields an unbiased observation average.
                sel = torch.randperm(len(theta), device=dev)[:physics_batch]
                u, logq = model.cvae.mixture_vi_samples(h[sel], components)
                nll = model.physics.unit_nll(u, counts[sel, None], mask[sel, None], exposure[sel, None],
                      nu[sel, None] if track == 'calibrated' else None, model.physics.axis[axes])
                nl, nq = nll.mean(), logq.mean()
                physical = nl + nq if objective == 'vi' else nl
                calls += len(sel) * components
            ramp = min(1., epoch / 5)
            loss = supervised + weight * ramp * physical
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            opt.zero_grad(set_to_none=True); loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            agg += np.array([supervised.item(), nl.item(), nq.item(), grad_norm.item()]) * len(theta)
            seen += len(theta)
        row = dict(epoch=epoch, supervised=agg[0]/seen, physical_nll=agg[1]/seen,
                   log_q=agg[2]/seen, grad_norm=agg[3]/seen, learning_rate=lr,
                   forward_samples=calls, elapsed_seconds=time.perf_counter()-started)
        timed_out = time.perf_counter()-started >= max_seconds
        if epoch in diagnostic_epochs:
            from .gradient_diagnostics import gradient_probe
            probes.extend(gradient_probe(model, probe_batch, axes, weight, epoch))
            write_json(output / 'gradient_probes.json', probes)
            torch.save(dict(model_kind='physics_joint_cvae',
                state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                model_config=asdict(mc), cvae_config=asdict(cc), task=task, track=track,
                feedback=feedback, joint=dim == 7, dataset_id=meta['dataset_id'], epoch=epoch),
                output / f'probe_epoch_{epoch:02d}.pt')
            print(dict(event='gradient_probe', epoch=epoch, values=[p['groups']['all'] for p in probes[-2:]]), flush=True)
        if epoch == 1 or epoch % validate_every == 0 or epoch == epochs or timed_out:
            val = validate(model, vl, dev, axes); row.update(val)
            if val['es'] < best:
                best = val['es']
                state = dict(model_kind='physics_joint_cvae', state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                             model_config=asdict(mc), cvae_config=asdict(cc), task=task, track=track,
                             feedback=feedback, joint=dim == 7, dataset_id=meta['dataset_id'], epoch=epoch, validation=val)
                torch.save(state, output / 'best.tmp'); (output / 'best.tmp').replace(output / 'best.pt')
        history.append(row); write_json(output / 'history.json', history); print(row, flush=True)
        if timed_out: break
    synchronize(dev)
    method.update(wall_seconds=time.perf_counter()-started, epochs_completed=len(history),
                  forward_samples=calls, checkpoint_sha256=file_hash(output/'best.pt'), best_es=best,
                  diagnostic_forward_samples=len(probe_indices)*sum(p['components'] for p in probes),
                  stop_reason='time_limit' if timed_out else 'epoch_limit')
    write_json(output/'method.json', method); write_json(output/'complete.json', method)
    return method


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('public','initial','output'): p.add_argument('--'+key, required=True)
    p.add_argument('--device', default='npu:0'); p.add_argument('--feedback', action='store_true')
    p.add_argument('--weight', type=float, default=0.); p.add_argument('--objective', default='vi')
    p.add_argument('--epochs', type=int, default=30); p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--learning-rate', type=float, default=5e-5); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-seconds', type=float, default=3600); p.add_argument('--components', type=int, default=16)
    train(**vars(p.parse_args()))
