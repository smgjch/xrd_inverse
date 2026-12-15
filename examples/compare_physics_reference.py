"""Matched empirical distributions versus the archived numerical posterior.

Energy distance here is between two finite empirical measures (V statistic),
not an unbiased population estimate. Illustrations are selected by reference
geometry alone, before inspecting the learned/refined distribution or truth.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist, pdist
from xrdbench.api import make_context
from xrdbench.io import (read_json, write_json, manifest, checked_load, concatenate,
                         load_npz, save_npz, file_hash, load_targets)
from xrdbench.metrics import cluster_ci
from examples.evaluate_physics_exploration import data_v2, summarize_output


def self_distance(x):
    return 2*pdist(x).sum()/len(x)**2


def main():
    p=argparse.ArgumentParser(); p.add_argument('--nas', required=True)
    p.add_argument('--tasks',nargs='+',default=['rutile','zno'])
    p.add_argument('--tracks',nargs='+',default=['calibrated','blind']);a=p.parse_args()
    nas=Path(a.nas); root=nas/'cvae_physics_20261204'; out=root/'reference_comparison'
    out.mkdir(exist_ok=True)
    rows=[]; paired=[]; figures=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9, 'axes.spines.top':False, 'axes.spines.right':False})
    for task in a.tasks:
        for track in a.tracks:
            public=nas/'benchmark_v0.2_pilot'/'data'/task/track/'v0.1+v0.2'/'public'
            arrays=data_v2(public,'test'); context=make_context(manifest(public))
            scope=nas/'physics128_posterior_20261202'/task/track
            refdir=scope/'bayes_posterior_pred'; meta=read_json(refdir/'manifest.json')
            ref=concatenate(checked_load(refdir, rec) for rec in meta['files'])
            lookup={str(s):i for i,s in enumerate(ref['ids'])}; idx=np.array([lookup[str(s)] for s in arrays['ids']])
            reference=ref['samples'][idx]
            diagnostic_path=scope/'per_observation_diagnostics.json'
            if diagnostic_path.exists():
                diags=read_json(diagnostic_path)
                assert len(diags)==len(ref['ids'])
                certified=np.array([diags[i]['certified_converged'] for i in idx],bool)
                certification_source='archived per-observation diagnostics'
            else:
                # The calibrated archive retained an aggregate audit and its
                # certified export, while the blind archive kept row records.
                assert track=='calibrated' and meta['metadata']['certified_convergence_rate']==1.0
                audit=read_json(scope/'convergence_audit.json')
                assert audit['overall_all_17_conditions']['certified_converged_fraction']==1.0
                certified=np.ones(len(idx),bool)
                certification_source='archived calibrated export certifies all observations; aggregate audit retained'
            dest=root/'evaluation'/task/track/'reference'/'test'/'numerical'
            if not (dest/'metrics.json').exists():
                summarize_output(dest,arrays,reference,public,public.parent/'private','test',
                    dict(stage='reference',method='numerical',iid=True,official_submission=True,
                         inference_seconds=meta['timing']['wall_clock_total_seconds'],
                         timing_scope='archived entire 2176-observation view, not v2 alone',
                         source_sha256=file_hash(refdir/'manifest.json'),
                         uncertified_v2_ids=arrays['ids'][~certified].tolist(),certification_source=certification_source))
            targets=load_npz(dest/'per_sample.npz')
            width=context.upper-context.lower; r=(reference-context.lower)/width
            rself=np.array([self_distance(x) for x in r]); rmean=r.mean(1)
            rcov=np.array([np.cov(x.T) for x in r]); eigen,vectors=np.linalg.eigh(rcov)
            paths=[]
            selection_path=root/'evaluation'/task/track/'p1'/'selection.json'
            if selection_path.exists():
                selected=read_json(selection_path)['selected_physics']
                paths += [root/'evaluation'/task/track/'p1'/'test'/v for v in ('base',selected)]
            for method,modes in [('mdn',('raw','svgd10')),('nsf',('raw','svgd10')),
                                 ('cvae',('raw','svgd5','svgd10','gd10','topk')),
                                 ('p1',('raw','svgd10'))]:
                paths += [root/'evaluation'/task/track/'p2_step0.03'/'test'/method/mode for mode in modes]
            values={}; samples_for_plot={}
            for path in paths:
                if not (path/'metrics.json').exists(): continue
                data=load_npz(path/'samples.npz'); assert np.array_equal(data['ids'],arrays['ids'])
                u=(data['samples']-context.lower)/width
                energy=np.array([2*cdist(x,y).mean()-self_distance(x)-ry for x,y,ry in zip(u,r,rself)])
                assert energy.min()>-1e-9
                proj=np.einsum('nsd,ndk->nsk',u-u.mean(1,keepdims=True),vectors)
                refproj=np.einsum('nsd,ndk->nsk',r-r.mean(1,keepdims=True),vectors)
                qwidth=np.diff(np.quantile(proj,[.05,.95],axis=1),axis=0)[0]
                rwidth=np.diff(np.quantile(refproj,[.05,.95],axis=1),axis=0)[0]
                met=load_npz(path/'per_sample.npz')
                metrics=dict(energy_distance=energy, reference_mean_distance=np.linalg.norm(u.mean(1)-rmean,axis=1),
                             narrow_direction_width_ratio=qwidth[:,0]/rwidth[:,0].clip(1e-10),
                             ridge_direction_width_ratio=qwidth[:,1]/rwidth[:,1].clip(1e-10),
                             empirical_es_gap=met['empirical_es']-targets['empirical_es'])
                tag=str(path.relative_to(root/'evaluation'/task/track)).replace('/','__')
                values[tag]=metrics; samples_for_plot[tag]=u
                save_npz(out/f'{task}_{track}_{tag}.npz',ids=arrays['ids'],group_ids=arrays['group_ids'],
                         condition=arrays['condition'],certified=certified,**metrics)
                row=dict(task=task,track=track,method=tag,uncertified_v2=int((~certified).sum()),
                         certification_source=certification_source,groups={})
                for name,sel in [('v2',np.ones(len(r),bool)),('mixed',np.char.startswith(arrays['condition'],'hard_mixed')),
                                 ('paired',np.char.startswith(arrays['condition'],'hard_paired')),('certified',certified)]:
                    row['groups'][name]={k:cluster_ci(v[sel],arrays['group_ids'][sel]) for k,v in metrics.items()}
                rows.append(row)
            for tag,metrics in values.items():
                if '__svgd' not in tag: continue
                other=tag.rsplit('__',1)[0]+'__raw'
                if other not in values: continue
                paired.append(dict(task=task,track=track,method=tag,against=other,
                    differences={k:cluster_ci(metrics[k]-values[other][k],arrays['group_ids'])
                                 for k in ('energy_distance','empirical_es_gap')},
                    certified_differences={k:cluster_ci((metrics[k]-values[other][k])[certified],arrays['group_ids'][certified])
                                 for k in ('energy_distance','empirical_es_gap')},
                    excluded_ids=arrays['ids'][~certified].tolist()))
            # Pick the median and 90th-percentile elongation among certified
            # mixed windows at exposure 300. This cannot favor any method.
            candidates=np.flatnonzero(certified & np.char.startswith(arrays['condition'],'hard_mixed') & (arrays['exposure']==300))
            ratio=eigen[:,1]/eigen[:,0].clip(1e-15)
            ordered=candidates[np.argsort(ratio[candidates],kind='stable')]
            for fraction in (.5,.9):
                i=ordered[round((len(ordered)-1)*fraction)]
                keys=[('raw','cVAE'),('svgd5','SVGD 5'),('svgd10','SVGD 10'),('gd10','GD 10'),('topk','Top-K')]
                fig,axs=plt.subplots(1,5,figsize=(14,3.2),sharex=True,sharey=True)
                clouds=[r[i]]
                for ax,(mode,label) in zip(axs,keys):
                    tag=f'p2_step0.03__test__cvae__{mode}'
                    ax.scatter(r[i,:,0],r[i,:,1],s=14,facecolors='none',edgecolors='#555555',
                               linewidths=.55,alpha=.7,zorder=3,label='Numerical reference',rasterized=True)
                    if tag in samples_for_plot:
                        cloud=samples_for_plot[tag][i]; clouds.append(cloud)
                        ax.scatter(cloud[:,0],cloud[:,1],s=9,c='#216a9c',alpha=.5,zorder=2,label=label,rasterized=True)
                    ax.set_title(label);ax.set_xlabel('a (prior-normalized)')
                merged=np.concatenate(clouds); lo,hi=np.quantile(merged,[0,1],axis=0); margin=np.maximum((hi-lo)*.08,.005)
                for ax in axs: ax.set_xlim(*(np.clip([lo[0]-margin[0],hi[0]+margin[0]],0,1))); ax.set_ylim(*(np.clip([lo[1]-margin[1],hi[1]+margin[1]],0,1)))
                axs[0].set_ylabel('c (prior-normalized)');axs[0].legend(fontsize=7)
                fig.suptitle(f'{task} / {track}: reference elongation quantile {fraction:g}; gray = numerical posterior',fontsize=10)
                fig.tight_layout(); name=f'ridge_{task}_{track}_q{int(fraction*100)}'
                fig.savefig(out/(name+'.png'),dpi=160);fig.savefig(out/(name+'.pdf'));plt.close(fig)
                figures.append(dict(file=name,observation_id=str(arrays['ids'][i]),condition=str(arrays['condition'][i]),
                                    reference_elongation=float(ratio[i]),selection='reference geometry only, exposure 300, certified'))
    write_json(out/'metrics.json',rows);write_json(out/'paired.json',paired);write_json(out/'figures.json',figures)
    print(dict(comparisons=len(rows),paired=len(paired),figures=len(figures)),flush=True)


if __name__=='__main__':main()
