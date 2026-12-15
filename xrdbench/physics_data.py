"""V2-only continuation data. Train nuisance recovery is explicitly supervised.

No private/test targets, no validation nuisance recovery, no new simulations.
Inference helpers identify v2 using only public mask and exposure.
"""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset
from .api import make_batch
from .convnext import features
from .io import checked_load, manifest
from .protocol import AXIS, HARD_WINDOWS, HARD_PRIOR, NUISANCE_NAMES, SEED, rng_seed


def hard_selection(task, mask, exposure):
    match = np.zeros(len(mask), dtype=bool)
    for ranges in HARD_WINDOWS[task].values():
        target = np.zeros(len(AXIS), dtype=bool)
        for lo, hi in ranges:
            target |= (AXIS >= lo) & (AXIS <= hi)
        match |= np.all(mask == target, axis=1)
    return match & np.isin(exposure, [100., 300., 1000.])


def hard_axis(task):
    mask = np.zeros(len(AXIS), dtype=bool)
    for ranges in HARD_WINDOWS[task].values():
        for lo, hi in ranges:
            mask |= (AXIS >= lo) & (AXIS <= hi)
    return np.flatnonzero(mask)


def recover_train_nuisance(ids):
    if any(':train:' not in str(i) for i in ids):
        raise ValueError('Nuisance recovery is allowed only for training observations')
    values = []
    for sample_id in ids:
        rng = np.random.default_rng(rng_seed(rng_seed(SEED, str(sample_id)), 'nuisance'))
        row = []
        for key in NUISANCE_NAMES:
            spec = HARD_PRIOR[key]
            lo, hi = spec['range']
            row.append(np.exp(rng.uniform(np.log(lo), np.log(hi)))
                       if spec['distribution'] == 'log_uniform' else rng.uniform(lo, hi))
        values.append(row)
    return np.array(values, dtype=np.float32)


def load_v2(public, split):
    if split not in ('train', 'val'):
        raise ValueError('Training/selection loader permits only train and val')
    meta = manifest(public)
    task = meta['config']['task']['task']
    lo, hi = np.array(meta['config']['task']['lower']), np.array(meta['config']['task']['upper'])
    axes = hard_axis(task)
    parts = [[] for _ in range(7)]
    groups, ids = set(), []
    rec = meta['splits'][split]
    for ro, rt in zip(rec['observations'], rec['targets']):
        obs, labels = checked_load(public, ro), checked_load(public, rt)
        if not np.array_equal(obs['ids'], labels['ids']):
            raise ValueError('Observation/target alignment failure')
        select = hard_selection(task, obs['mask'], obs['exposure'])
        if not select.any():
            continue
        batch = make_batch(obs, select)
        x, md = features(batch)
        nuisance = (recover_train_nuisance(batch.ids) if split == 'train'
                    else np.nan_to_num(batch.nuisance, nan=0.).astype(np.float32))
        if split == 'train' and meta['config']['track'] == 'calibrated':
            np.testing.assert_allclose(nuisance, batch.nuisance, atol=1e-7, rtol=1e-6)
        tensors = (x, md, ((labels['theta'][select] - lo) / (hi - lo)).astype(np.float32),
                   batch.counts[:, axes].astype(np.float32), batch.mask[:, axes],
                   batch.exposure.astype(np.float32), nuisance)
        for dest, a in zip(parts, tensors):
            dest.append(a)
        ids.extend(batch.ids.tolist())
        groups.update(obs['group_ids'][select].tolist())
    return TensorDataset(*(torch.from_numpy(np.concatenate(p)) for p in parts)), groups, ids, axes
