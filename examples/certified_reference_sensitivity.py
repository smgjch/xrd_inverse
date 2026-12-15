"""Paired reference-distance checks excluding archived uncertified observations."""
import argparse
from pathlib import Path
import numpy as np
from xrdbench.io import read_json, load_npz, write_json
from xrdbench.metrics import cluster_ci

p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args()
root=Path(a.root)/'reference_comparison';pairs=read_json(root/'paired.json');cache={}
def get(task,track,tag):
    path=root/f'{task}_{track}_{tag}.npz'
    if path not in cache:cache[path]=load_npz(path)
    return cache[path]
for pair in pairs:
    x=get(pair['task'],pair['track'],pair['method']);y=get(pair['task'],pair['track'],pair['against'])
    assert np.array_equal(x['ids'],y['ids']) and np.array_equal(x['certified'],y['certified'])
    sel=x['certified']
    pair['certified_differences']={k:cluster_ci((x[k]-y[k])[sel],x['group_ids'][sel])
        for k in ('energy_distance','empirical_es_gap')}
    pair['excluded_ids']=x['ids'][~sel].tolist()
write_json(root/'paired.json',pairs)
print([dict(task=p['task'],track=p['track'],excluded=len(p['excluded_ids']),
            energy_distance=p['certified_differences']['energy_distance'])
       for p in pairs if p['method']=='p2_step0.03__test__cvae__svgd10'],flush=True)
