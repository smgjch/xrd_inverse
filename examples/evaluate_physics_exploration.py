"""V2 research evaluation with frozen selections and explicitly separate P2 metrics.

No changes to the benchmark submission contract. P2 empirical-distribution
scores are diagnostics, never re-labelled as official iid posterior scores.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from xrdbench.api import make_batch, make_context, sample_seeds
from xrdbench.convnext import set_device, synchronize
from xrdbench.io import (manifest, iter_observations, concatenate, load_targets,
                         save_npz, write_json, file_hash, read_json, checked_load)
from xrdbench.physics_data import hard_selection, hard_axis
from xrdbench.physics_cvae import Adapter as PhysicsAdapter
from xrdbench.torch_physics import TorchXRD
from xrdbench.particle_refinement import refine
from xrdbench.metrics import posterior_metrics, point_metrics, cluster_ci
from xrdbench.protocol import rng_seed


def data_v2(public, split, limit_groups=0):
    task = manifest(public)['config']['task']['task']
    arrays = concatenate(iter_observations(public, split, 'physics128'))
    select = hard_selection(task, arrays['mask'], arrays['exposure'])
    if limit_groups:
        groups = sorted(set(arrays['group_ids']),key=lambda g:rng_seed('physics-view-v1',g))[:limit_groups]
        select &= np.isin(arrays['group_ids'],groups)
    return {k:v[select] for k,v in arrays.items()}


def evaluate_samples(samples, truth, lower, upper, ids, *, iid):
    point = np.median(samples,axis=1)
    m = point_metrics(point,truth,lower,upper)
    # Intervals are defined for an empirical measure too; strip iid rank/ES.
    p = posterior_metrics(samples,truth,lower,upper,ids)
    m['mre_percent'] = m['absolute_relative_error'].mean(-1)*100
    m['coverage90'] = p['marginal_coverage_0.9'].mean(-1)*100
    m['width90'] = p['interval_width_normalized_0.9'].mean(-1)*100
    u = (samples-lower)/(upper-lower); target = (truth-lower)/(upper-lower)
    empirical = []
    for i in range(len(u)):
        d = np.linalg.norm(u[i,:,None,:]-u[i,None,:,:],axis=-1)
        empirical.append(np.linalg.norm(u[i]-target[i],axis=-1).mean()-.5*d.mean())
    m['empirical_es'] = np.array(empirical)
    if iid: m['official_iid_es'] = p['energy_score']
    return m


def summarize_output(root, arrays, samples, public, private, split, info):
    # Predict/write first; labels are only opened in this scoring stage.
    root = Path(root); root.mkdir(parents=True,exist_ok=False)
    save_npz(root/'samples.npz',ids=arrays['ids'],group_ids=arrays['group_ids'],condition=arrays['condition'],samples=samples)
    info.update(samples_sha256=file_hash(root/'samples.npz'))
    labels = load_targets(public,split,private if split=='test' else None)
    index = {str(s):i for i,s in enumerate(labels['ids'])}
    truth = np.stack([labels['theta'][index[str(s)]] for s in arrays['ids']])
    context = make_context(manifest(public))
    m = evaluate_samples(samples,truth,context.lower,context.upper,arrays['ids'],iid=info['iid'])
    save_npz(root/'per_sample.npz',ids=arrays['ids'],group_ids=arrays['group_ids'],condition=arrays['condition'],**m)
    result = {'metadata':info,'groups':{}}
    for name,sel in [('v2',np.ones(len(truth),dtype=bool)),
                     ('mixed',np.char.startswith(arrays['condition'],'hard_mixed')),
                     ('paired',np.char.startswith(arrays['condition'],'hard_paired'))]:
        result['groups'][name] = {k:cluster_ci(m[k][sel],arrays['group_ids'][sel])
                                   for k in ('mre_percent','empirical_es','coverage90','width90')}
        if info['iid']:
            result['groups'][name]['official_iid_es'] = cluster_ci(m['official_iid_es'][sel],arrays['group_ids'][sel])
    write_json(root/'metrics.json',result)
    print(json.dumps(dict(path=str(root),n=len(truth),**{k:v['mean'] for k,v in result['groups']['v2'].items()})),flush=True)
    return result


def evaluate_p1(public, private, out, runs, device, split='test'):
    context = make_context(manifest(public)); arrays = data_v2(public,split)
    variants = ['base','feedback','vi','feedback_vi','naive','feedback_vi_01']
    records = {v:read_json(runs/v/'complete.json') for v in variants}
    # This record is frozen BEFORE any test labels are opened.
    candidates = ['vi','feedback_vi','feedback_vi_01']
    selected = min(candidates,key=lambda v:records[v]['best_es'])
    selection = dict(selected_physics=selected,validation_es={v:records[v]['best_es'] for v in variants},
                     selection_data='full validation v2, 3072 spectra; 256 fixed samples',test_used=False)
    selection_path = out/'selection.json'
    if selection_path.exists():
        if read_json(selection_path)!=selection: raise ValueError('Frozen selection changed')
    else: write_json(selection_path,selection)
    for variant in variants:
        dest = out/split/variant
        if (dest/'metrics.json').exists(): continue
        adapter = PhysicsAdapter(context,runs/variant/'best.pt')
        samples=[]; tick=time.perf_counter()
        for i in range(0,len(arrays['ids']),32):
            b=make_batch(arrays,slice(i,i+32)); samples.append(adapter.predict(b,256,sample_seeds(b,0))['samples'])
        synchronize(device)
        summarize_output(dest,arrays,np.concatenate(samples),public,private,split,
                         dict(method=variant,stage='P1',iid=True,official_submission=False,
                              inference_seconds=time.perf_counter()-tick,checkpoint_sha256=file_hash(runs/variant/'best.pt')))
    return selected


def adapter_for(method, task, track, nas, context, runs, selected):
    if method=='p1': return PhysicsAdapter(context,runs/selected/'best.pt')
    path = (nas/'nsf_pilot_20261124'/'runs'/task/track/'seed0'/'best.pt' if method=='nsf'
            else nas/'fair_startline_20261202'/'runs'/method/task/track/'seed0'/'best.pt')
    cls = getattr(importlib.import_module('xrdbench.'+method),'Adapter')
    return cls(context,path)


def joint_samples(adapter, method, batch, n, context, device):
    seeds=sample_seeds(batch,0)
    if method=='p1': return adapter.predict_joint(batch,n,seeds)
    raw=adapter.predict(batch,n,seeds)['samples']
    u=torch.tensor(((raw-context.lower)/(context.upper-context.lower)).astype(np.float32),device=device)
    if context.track=='blind':
        # Independent public-prior initialization, same stream for every old model.
        nu=np.stack([np.random.default_rng(rng_seed('p2-nuisance',int(s))).uniform(size=(n,5)) for s in seeds])
        u=torch.cat((u,torch.tensor(nu,dtype=torch.float32,device=device)),-1)
    return u


def evaluate_p2(public,private,out,runs,nas,device,selected,split='test',limit_groups=0,step_size=.03):
    context=make_context(manifest(public)); task=context.task; track=context.track
    arrays=data_v2(public,split,limit_groups)
    axes_np=hard_axis(task); axes=torch.tensor(axes_np,device=device)
    op=TorchXRD(task,dtype=torch.float32).to(device)
    modes=['raw','svgd5','svgd10','gd10','topk']
    for method in ('mdn','nsf','cvae','p1'):
        method_out=out/split/method
        if all((method_out/m/'metrics.json').exists() for m in modes): continue
        adapter=adapter_for(method,task,track,nas,context,runs,selected)
        outputs={m:[] for m in modes}; timing={m:0. for m in modes}; diagnostics=[]
        for i in range(0,len(arrays['ids']),4):
            b=make_batch(arrays,slice(i,i+4)); started=time.perf_counter()
            u=joint_samples(adapter,method,b,256,context,device); synchronize(device)
            timing['raw']+=time.perf_counter()-started
            outputs['raw'].append(u[...,:2].cpu().numpy())
            counts=torch.tensor(b.counts[:,axes_np].astype(np.float32),device=device)
            mask=torch.tensor(b.mask[:,axes_np],device=device)
            exposure=torch.tensor(b.exposure.astype(np.float32),device=device)
            nu=torch.tensor(b.nuisance.astype(np.float32),device=device) if track=='calibrated' else None
            for mode,steps,repulsive in [('svgd5',5,True),('svgd10',10,True),('gd10',10,False)]:
                started=time.perf_counter()
                refined,diag=refine(op,u,counts,mask,exposure,nu,axis=op.axis[axes],steps=steps,
                                    step_size=step_size,repulsion=repulsive)
                synchronize(device); timing[mode]+=time.perf_counter()-started
                outputs[mode].append(refined[...,:2].cpu().numpy())
                if i==0: diagnostics.append(dict(mode=mode,**diag))
            started=time.perf_counter()
            pool=joint_samples(adapter,method,b,2560,context,device)
            values=[]
            with torch.no_grad():
                for j in range(0,2560,128):
                    values.append(op.unit_nll(pool[:,j:j+128],counts[:,None],mask[:,None],exposure[:,None],
                                              None if nu is None else nu[:,None],axis=op.axis[axes]))
                order=torch.cat(values,1).argsort(1)[:,:256]
                top=pool.gather(1,order[...,None].expand(-1,-1,pool.shape[-1]))
            synchronize(device); timing['topk']+=time.perf_counter()-started
            outputs['topk'].append(top[...,:2].cpu().numpy())
            if i%64==0: print(dict(event='p2_progress',method=method,split=split,rows=i+len(b.ids),total=len(arrays['ids'])),flush=True)
        for mode in modes:
            dest=method_out/mode
            if (dest/'metrics.json').exists(): continue
            unit=np.concatenate(outputs[mode]); samples=context.lower+unit*(context.upper-context.lower)
            info=dict(method=method,mode=mode,stage='P2',iid=mode=='raw',official_submission=False,
                      score_interpretation='ES of empirical particle measure; not unbiased iid posterior ES',
                      inference_seconds=timing[mode],base_inference_seconds=timing['raw'],
                      forward_samples_per_observation={'raw':0,'svgd5':1280,'svgd10':2560,'gd10':2560,'topk':2560}[mode],
                      step_size=step_size,particles=256,diagnostics=diagnostics,
                      nuisance_initialization='joint cVAE' if method=='p1' else 'independent public prior (blind only)',
                      posterior_convergence_certified=False,topk_is_candidate_diagnostic=mode=='topk')
            summarize_output(dest,arrays,samples,public,private,split,info)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--nas',required=True); p.add_argument('--device',default='npu:0')
    p.add_argument('--tasks',nargs='+',default=['rutile','zno']);p.add_argument('--tracks',nargs='+',default=['calibrated','blind'])
    p.add_argument('--stage',choices=['p1','p2'],required=True);p.add_argument('--split',default='test')
    p.add_argument('--limit-groups',type=int,default=0);p.add_argument('--step-size',type=float,default=.03)
    args=p.parse_args();torch.set_num_threads(4);device=set_device(args.device);os.environ['XRD_BENCH_DEVICE']=args.device
    nas=Path(args.nas);root=nas/'cvae_physics_20261204'
    for task in args.tasks:
        for track in args.tracks:
            data=nas/'benchmark_v0.2_pilot'/'data'/task/track/'v0.1+v0.2'
            out=root/'evaluation'/task/track;runs=root/'runs'/task/track
            if args.stage=='p1': evaluate_p1(data/'public',data/'private',out/'p1',runs,device,args.split)
            else:
                selected=read_json(out/'p1'/'selection.json')['selected_physics']
                evaluate_p2(data/'public',data/'private',out/f'p2_step{args.step_size:g}',runs,nas,device,selected,
                            args.split,args.limit_groups,args.step_size)


if __name__=='__main__': main()
