"""Locked pilot distributions versus the archived numerical posterior reference."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from xrdbench.io import read_json,write_json,load_npz,save_npz,checked_load,concatenate,manifest,file_hash
from xrdbench.api import make_context
from xrdbench.study_metrics import score_output
from xrdbench.posterior_geometry import geometry_metrics
from xrdbench.metrics import cluster_ci
from xrdbench.protocol import rng_seed
from xrdbench.study_statistics import paired_pilot_comparison,holm_adjust


def reference_certification(refroot, metadata, n, track):
    """Use retained row records or a verified all-certified calibrated export."""
    path=refroot/'per_observation_diagnostics.json'
    audit=read_json(refroot/'convergence_audit.json')
    declared=metadata['metadata']['certified_convergence_rate']
    if path.exists():
        diags=read_json(path);assert len(diags)==n
        # The original exporter preserves observation-index order for both
        # samples and diagnostics, including in-place Blind escalations.
        certified=np.array([r['certified_converged'] for r in diags],bool)
        assert abs(certified.mean()-declared)<1e-12
        source=dict(kind='archived observation-order diagnostics',sha256=file_hash(path))
    else:
        assert track=='calibrated' and declared==1.
        assert audit['overall_all_17_conditions']['certified_converged_fraction']==1.
        assert audit['overall_all_17_conditions']['n_observations']==n
        certified=np.ones(n,bool)
        source=dict(kind='all-certified calibrated export and aggregate audit; row records not retained',
                    sha256=file_hash(refroot/'convergence_audit.json'))
    assert abs(certified.mean()-audit['overall_all_17_conditions']['certified_converged_fraction'])<1e-12
    return certified,source


def main():
    p=argparse.ArgumentParser();p.add_argument('--nas',required=True);a=p.parse_args()
    nas=Path(a.nas);root=nas/'confirmation_20261204';output=root/'pilot_analysis';output.mkdir(exist_ok=True)
    rows=[];boundary=[];primary=[];fallback_rows=[];geometry_pairs=[];point_rows=[];confound=[];certification_sources=[]
    for task in ('rutile','zno'):
        for track in ('calibrated','blind'):
            public=nas/'benchmark_v0.2_pilot/data'/task/track/'v0.1+v0.2/public'
            context=make_context(manifest(public));private=public.parent/'private'
            refroot=nas/'physics128_posterior_20261202'/task/track
            rm=read_json(refroot/'bayes_posterior_pred/manifest.json')
            assert rm['dataset_id']==context.dataset_id and rm['view']=='physics128'
            ref=concatenate(checked_load(refroot/'bayes_posterior_pred',r) for r in rm['files'])
            all_certified,certification_source=reference_certification(refroot,rm,len(ref['ids']),track)
            certification_sources.append(dict(task=task,track=track,**certification_source))
            lookup={str(x):i for i,x in enumerate(ref['ids'])}
            assert len(lookup)==len(ref['ids'])
            for method_dir in sorted((root/'pilot_audit'/task/track).iterdir()):
                if not (method_dir/'complete.json').exists():raise ValueError('Incomplete pilot audit: '+str(method_dir))
                method=method_dir.name;dest=output/task/track/method;dest.mkdir(parents=True,exist_ok=True)
                results={};predictions={};reference=None;certified=None;expected_ids=None
                for mode in ('raw','svgd10','gd10','topk'):
                    source=method_dir/mode/'native';pred=load_npz(source/'predictions.npz');predictions[mode]=pred['samples']
                    if expected_ids is None:expected_ids=pred['ids']
                    else:assert np.array_equal(expected_ids,pred['ids'])
                    idx=np.array([lookup[str(x)] for x in pred['ids']]);reference=ref['samples'][idx]
                    certified=all_certified[idx]
                    geom=geometry_metrics(pred['samples'],reference,context.lower,context.upper)
                    save_npz(dest/(mode+'_geometry.npz'),ids=pred['ids'],group_ids=pred['group_ids'],condition=pred['condition'],certified=certified,**geom)
                    results[mode]=read_json(source/'metrics.json')
                    for condition in np.unique(pred['condition']):
                        for subset,valid in [('all',np.ones(len(idx),bool)),('certified_only',certified)]:
                            sel=(pred['condition']==condition)&valid
                            if sel.any():rows.append(dict(task=task,track=track,method=method,mode=mode,condition=str(condition),reference_subset=subset,
                                numerical_reference='nominal-model posterior; convergence is not model adequacy',
                                **{k:cluster_ci(v[sel],pred['group_ids'][sel]) for k,v in geom.items()}))
                numerical=dest/'numerical'
                if not (numerical/'metrics.json').exists():
                    score_output(numerical,pred,public,'test',dict(iid=False,method='numerical_reference',
                        reference_manifest_sha256=file_hash(refroot/'bayes_posterior_pred/manifest.json'),
                        numerical_reference='finite adaptive grid/SMC approximation',certified_fraction=float(certified.mean()),
                        certification_source=certification_source),
                        samples=reference,private=private)
                results['numerical']=read_json(numerical/'metrics.json');predictions['numerical']=reference
                colors=dict(raw='#555555',svgd10='#1b78a8',gd10='#d36a19',topk='#ad3653',numerical='#237d44')
                # Reliability and rank diagnostics are stratified, never pool OOD with ID.
                for condition in ['v0.2','voigt_ood','broad_ood','drop30_ood','window26_30_stress','no_signal_stress']:
                    if condition not in results['raw']['groups']:continue
                    fig,axes=plt.subplots(1,3,figsize=(12,3.4))
                    axes[0].plot([0,1],[0,1],color='.75',ls='--',lw=1)
                    for mode,result in results.items():
                        group=result['groups'][condition];curve=group['coverage_curve']
                        levels=np.array(sorted(float(x) for x in curve));means=[curve[str(x)]['macro_cluster']['mean'] for x in levels]
                        axes[0].plot(levels,means,'o-',color=colors[mode],label=mode,ms=3)
                        for j in range(2):
                            hist=np.array(group['rank_histogram'][j],float)
                            axes[1+j].stairs(hist/hist.sum(),np.arange(11),color=colors[mode],label=mode)
                    axes[0].set(xlim=(.45,1),ylim=(0,1),xlabel='Nominal level',ylabel='Marginal coverage')
                    axes[0].legend(fontsize=7)
                    for j in range(2):axes[j+1].set(xlabel=f'Parameter {context.parameter_names[j]} rank bin',ylabel='Fraction')
                    fig.suptitle(f'{task} / {track} / {method} / {condition}\nParticle ranks are descriptive; no iid uniformity test',fontsize=10)
                    fig.tight_layout();fig.savefig(dest/(condition+'_reliability_ranks.pdf'));plt.close(fig)
                # Cases chosen using only reference anisotropy, with unique structures.
                g=geometry_metrics(reference,reference,context.lower,context.upper)
                candidates=np.flatnonzero(np.char.startswith(pred['condition'],'hard_mixed')&certified)
                order=sorted(candidates,key=lambda i:(-g['reference_anisotropy'][i],rng_seed('geometry-case',str(pred['ids'][i]))))
                selected=[];seen=set()
                for i in order:
                    if pred['group_ids'][i] in seen:continue
                    selected.append(i);seen.add(pred['group_ids'][i])
                    if len(selected)==4:break
                if selected:
                    fig,axes=plt.subplots(len(selected),5,figsize=(13,2.5*len(selected)),squeeze=False)
                    for row,i in enumerate(selected):
                        for col,(mode,draws) in enumerate(predictions.items()):
                            u=(draws[i]-context.lower)/(context.upper-context.lower)
                            axes[row,col].scatter(u[:,0],u[:,1],s=3,alpha=.3,color=colors[mode])
                            axes[row,col].set(xlim=(0,1),ylim=(0,1),title=mode if row==0 else '',
                                xlabel=r'$(a-a_{\min})/\Delta a$',ylabel=r'$(c-c_{\min})/\Delta c$')
                    fig.tight_layout();fig.savefig(dest/'reference_selected_ridges.pdf');plt.close(fig)
                    write_json(dest/'ridge_case_selection.json',dict(rule='largest reference anisotropy among certified hard_mixed; unique structure; no neural score selection',ids=pred['ids'][selected].tolist()))
                for wrapper in ('native','fallback'):
                    for mode in ('raw','svgd10','gd10','topk'):
                        metric=read_json(method_dir/mode/wrapper/'metrics.json')
                        fallback_rows.append(dict(task=task,track=track,method=method,mode=mode,wrapper=wrapper,
                            no_signal=metric['groups']['no_signal_stress'],
                            zero_count_observations=metric['metadata']['zero_count_observations'],
                            empty_mask_observations=metric['metadata']['empty_mask_observations']))
                raw=load_npz(method_dir/'raw/native/per_sample.npz')
                for mode in ('svgd10','gd10','topk'):
                    m=load_npz(method_dir/mode/'native/per_sample.npz');assert np.array_equal(raw['ids'],m['ids'])
                    gr=load_npz(dest/'raw_geometry.npz');gm=load_npz(dest/(mode+'_geometry.npz'))
                    for subset,valid in [('all',np.ones(len(m['ids']),bool)),('certified_only',gm['certified'])]:
                        select=np.char.startswith(m['condition'],'hard_')&valid
                        geometry_pairs.append(dict(task=task,track=track,method=method,mode=mode,reference_subset=subset,
                            energy_distance=cluster_ci((gm['energy_distance']-gr['energy_distance'])[select],m['group_ids'][select])))
                    if mode=='svgd10' and method in ('mdn','nsf','cvae','p1'):
                        sel=np.char.startswith(raw['condition'],'hard_')
                        primary.append(dict(task=task,track=track,method=method,
                            **paired_pilot_comparison(m['empirical_es'][sel],raw['empirical_es'][sel],raw['group_ids'][sel])))
                    for condition in np.unique(raw['condition']):
                        sel=raw['condition']==condition
                        boundary.append(dict(task=task,track=track,method=method,mode=mode,condition=str(condition),
                            differences={k:cluster_ci(m[k][sel]-raw[k][sel],raw['group_ids'][sel]) for k in ('empirical_es','coverage90','mre_percent','width90')}))
            # Full-view nuisance/head contrast; fixed old feedback-only controls
            # separately isolate the physical objective on the common p128 view.
            if track=='blind':
                head_root=root/'pilot_iid_full'/task/track
                left=load_npz(head_root/'joint_base/native/per_sample.npz')
                right=load_npz(head_root/'2d_base/native/per_sample.npz')
                assert np.array_equal(left['ids'],right['ids'])
                sel=np.char.startswith(left['condition'],'hard_')
                confound.append(dict(task=task,track=track,contrast='7d_no_physics_minus_2d_no_physics',view='full512',
                    differences={k:cluster_ci((left[k]-right[k])[sel],left['group_ids'][sel]) for k in ('official_iid_es','coverage90','mre_percent')}))
            old=nas/'cvae_physics_20261204'
            selected=read_json(old/'evaluation'/task/track/'p1/selection.json')['selected_physics']
            matched='feedback' if selected=='feedback_vi' else 'base'
            previous=load_npz(old/'evaluation'/task/track/'p1/test'/matched/'per_sample.npz')
            current=load_npz(root/'pilot_audit'/task/track/'p1/raw/native/per_sample.npz')
            mapping={str(x):i for i,x in enumerate(current['ids'])}
            ix=np.array([mapping[str(x)] for x in previous['ids']])
            confound.append(dict(task=task,track=track,contrast='selected_P1_minus_architecture_matched_no_physics',
                matched_control=matched,view='physics128',
                differences={k:cluster_ci(current[k][ix]-previous[k],previous['group_ids']) for k in ('official_iid_es','coverage90','mre_percent')}))
            point_root=root/'pilot_point_audit'/task/track
            assert read_json(point_root/'complete.json')['completed']
            pr=load_npz(point_root/'raw/per_sample.npz');pg=load_npz(point_root/'gd10/per_sample.npz')
            assert np.array_equal(pr['ids'],pg['ids'])
            cloud=load_npz(point_root/'perturbation_cloud_diagnostic.npz')
            assert np.array_equal(pr['ids'],cloud['ids'])
            ri=np.array([lookup[str(x)] for x in cloud['ids']])
            geometry=geometry_metrics(cloud['samples'],ref['samples'][ri],context.lower,context.upper)
            save_npz(output/task/track/'point_cloud_geometry.npz',ids=cloud['ids'],group_ids=cloud['group_ids'],
                condition=cloud['condition'],**geometry)
            selections={'v0.2':np.char.startswith(pr['condition'],'hard_')}
            selections.update({str(c):pr['condition']==c for c in np.unique(pr['condition'])})
            for name,sel in selections.items():
                point_rows.append(dict(task=task,track=track,domain=name,cloud_is_posterior=False,
                    raw_mre=cluster_ci(pr['mre_percent'][sel],pr['group_ids'][sel]),
                    gd10_mre=cluster_ci(pg['mre_percent'][sel],pr['group_ids'][sel]),
                    delta_mre=cluster_ci((pg['mre_percent']-pr['mre_percent'])[sel],pr['group_ids'][sel]),
                    diagnostic_cloud_geometry={k:cluster_ci(v[sel],pr['group_ids'][sel]) for k,v in geometry.items()}))
    write_json(output/'confound_pairs.json',confound)
    write_json(output/'reference_certification_sources.json',certification_sources)
    write_json(output/'paired_reference_geometry.json',geometry_pairs)
    write_json(output/'point_physics_control.json',point_rows)
    assert len(primary)==16,'Incomplete exploratory family'
    for row,pval in zip(primary,holm_adjust([x['p_value'] for x in primary])):row['holm_p_value']=float(pval)
    write_json(output/'pilot_exploratory_family.json',primary)
    write_json(output/'public_fallback.json',fallback_rows)
    write_json(output/'reference_geometry.json',rows);write_json(output/'ood_boundary_paired.json',boundary)
    write_json(output/'complete.json',dict(complete=True,method_lock_sha256=file_hash(root/'pilot_method_lock.json')))


if __name__=='__main__':main()
