"""Auditable aggregate report and paired group bootstrap, with no selection on test."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from xrdbench.io import read_json, load_npz, write_json, file_hash
from xrdbench.metrics import cluster_ci

p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();root=Path(a.root)
rows=[];paths=[]
for path in sorted((root/'evaluation').glob('*/*/*/test/**/metrics.json')):
    r=read_json(path);rel=path.relative_to(root/'evaluation');info=r['metadata']
    row=dict(task=rel.parts[0],track=rel.parts[1],stage=info['stage'],method=info['method'],
             mode=info.get('mode','raw'),iid=info['iid'],path=str(path.parent))
    for window,g in r['groups'].items():
        for key,v in g.items(): row[f'{window}_{key}']=v['mean']
    row['seconds']=info['inference_seconds'];rows.append(row);paths.append(path)
keys=sorted(set().union(*(set(r) for r in rows))) if rows else []
with (root/'matrix.csv').open('w') as f:
    writer=csv.DictWriter(f,keys);writer.writeheader();writer.writerows(rows)
pairs=[]
for row in rows:
    path=Path(row['path']);other=None
    if row['stage']=='P1' and row['method']!='base': other=path.parent/'base'
    elif row['stage']=='P2' and row['mode']!='raw': other=path.parent/'raw'
    if other is None or not (other/'per_sample.npz').exists(): continue
    x=load_npz(path/'per_sample.npz');y=load_npz(other/'per_sample.npz')
    assert np.array_equal(x['ids'],y['ids'])
    pair=dict(task=row['task'],track=row['track'],stage=row['stage'],
              method=row['method'],mode=row['mode'],against=str(other),differences={})
    for name,sel in [('v2',np.ones(len(x['ids']),dtype=bool)),
                     ('mixed',np.char.startswith(x['condition'],'hard_mixed')),
                     ('paired',np.char.startswith(x['condition'],'hard_paired'))]:
        metrics=['mre_percent','empirical_es','coverage90','width90']
        if 'official_iid_es' in x and 'official_iid_es' in y: metrics.append('official_iid_es')
        pair['differences'][name]={k:cluster_ci((x[k]-y[k])[sel],x['group_ids'][sel]) for k in metrics}
    pairs.append(pair)
    if row['stage']=='P1' and row['method']=='feedback_vi':
        for control in ('feedback','vi','naive'):
            control_path=path.parent/control
            y=load_npz(control_path/'per_sample.npz');assert np.array_equal(x['ids'],y['ids'])
            p=dict(task=row['task'],track=row['track'],stage='P1',method=row['method'],
                   mode='raw',against=str(control_path),differences={})
            for name,sel in [('v2',np.ones(len(x['ids']),dtype=bool)),
                             ('mixed',np.char.startswith(x['condition'],'hard_mixed')),
                             ('paired',np.char.startswith(x['condition'],'hard_paired'))]:
                p['differences'][name]={k:cluster_ci((x[k]-y[k])[sel],x['group_ids'][sel])
                    for k in ('mre_percent','empirical_es','official_iid_es','coverage90','width90')}
            pairs.append(p)
    if row['stage']=='P2' and row['mode']=='svgd10':
        for control in ('gd10','topk'):
            control_path=path.parent/control
            if not (control_path/'per_sample.npz').exists(): continue
            y=load_npz(control_path/'per_sample.npz');assert np.array_equal(x['ids'],y['ids'])
            p=dict(task=row['task'],track=row['track'],stage='P2',method=row['method'],
                   mode='svgd10',against=str(control_path),differences={})
            for name,sel in [('v2',np.ones(len(x['ids']),dtype=bool)),
                             ('mixed',np.char.startswith(x['condition'],'hard_mixed')),
                             ('paired',np.char.startswith(x['condition'],'hard_paired'))]:
                p['differences'][name]={k:cluster_ci((x[k]-y[k])[sel],x['group_ids'][sel])
                                        for k in ('mre_percent','empirical_es','coverage90','width90')}
            pairs.append(p)
write_json(root/'paired_comparisons.json',pairs)
write_json(root/'result_manifest.json',dict(inputs=[dict(path=str(p),sha256=file_hash(p)) for p in paths],
                                            rows=len(rows),pairs=len(pairs)))
lines=['# cVAE + Physics P0–P2 pilot results','',
       'P1: raw learned posterior. P2: empirical dependent-particle diagnostics, separate from the frozen iid submission protocol.',
       'Single training seed; v2 continuation from the frozen fair-startline checkpoints. No confirmation-set claim.','',
       '| Task | Track | Stage | Method | Mode | MRE % | ES (empirical) | C90 % | W90 % |',
       '|---|---|---|---|---|---:|---:|---:|---:|']
for r in rows:
    lines.append('| {task} | {track} | {stage} | {method} | {mode} | {v2_mre_percent:.4f} | {v2_empirical_es:.5f} | {v2_coverage90:.2f} | {v2_width90:.2f} |'.format(**r))
(root/'results.md').write_text('\n'.join(lines)+'\n')
print(dict(rows=len(rows),pairs=len(pairs),report=str(root/'results.md')))
