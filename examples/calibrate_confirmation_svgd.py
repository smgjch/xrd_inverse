"""Small preregistered validation sweep and fixed-budget point controls."""
import argparse
import importlib
import os
from pathlib import Path
import time
import numpy as np
import torch
from examples.evaluate_physics_exploration import data_v2, summarize_output
from xrdbench.api import make_context,make_batch,sample_seeds
from xrdbench.convnext import set_device,synchronize
from xrdbench.io import read_json,write_json,manifest,file_hash,load_npz
from xrdbench.metrics import cluster_ci
from xrdbench.physics_cvae import Adapter as JointAdapter
from xrdbench.physics_data import hard_axis
from xrdbench.particle_refinement import refine
from xrdbench.protocol import rng_seed
from xrdbench.study_metrics import score_output
from xrdbench.torch_physics import TorchXRD


def draw(adapter,batch,context,device,n=256):
    seeds=sample_seeds(batch,0)
    if isinstance(adapter,JointAdapter):u=adapter.predict_joint(batch,n,seeds)
    else:
        samples=adapter.predict(batch,n,seeds)['samples']
        u=torch.tensor((samples-context.lower)/(context.upper-context.lower),dtype=torch.float32,device=device)
    if context.track=='blind' and u.shape[-1]==2:
        nu=np.stack([np.random.default_rng(rng_seed('p2-nuisance',int(s))).random((n,5)) for s in seeds])
        u=torch.cat((u,torch.tensor(nu,dtype=torch.float32,device=device)),-1)
    return u


def main():
    p=argparse.ArgumentParser();p.add_argument('--nas',required=True);p.add_argument('--device',default='npu:0')
    a=p.parse_args();nas=Path(a.nas);root=nas/'confirmation_20261204';old=nas/'cvae_physics_20261204'
    assert (root/'pilot_p1_decision.json').exists(),'P1/2D validation gate has not completed'
    plan=read_json(root/'plan.json')['stage1'];selections=[]
    rules_path=Path(__file__).parents[1]/'docs/confirmation_freeze_rules.json'
    rules=read_json(rules_path)
    write_json(root/'freeze_rules.json',rules)
    joint_checks=[]
    for prototype in ('rutile','zno'):
        scope=root/'pilot_validation'/prototype/'blind'
        base=read_json(scope/'base/metrics.json')['groups']['v2']
        twod=read_json(scope/'2d_base/metrics.json')['groups']['v2']
        joint_checks.append(dict(task=prototype,
            es_better=base['official_iid_es']['mean']<twod['official_iid_es']['mean'],
            coverage_not_worse=abs(base['coverage90']['mean']-90)<=abs(twod['coverage90']['mean']-90)+1))
    include_joint=all(x['es_better'] and x['coverage_not_worse'] for x in joint_checks)
    write_json(root/'joint_head_selection.json',dict(include_joint=include_joint,checks=joint_checks,
        selection_only=True,causal_gain_proven=False,test_used=False))
    device=set_device(a.device);os.environ['XRD_BENCH_DEVICE']=a.device;torch.set_num_threads(4)
    for task in ('rutile','zno'):
        for track in ('calibrated','blind'):
            public=nas/'benchmark_v0.2_pilot/data'/task/track/'v0.1+v0.2/public'
            context=make_context(manifest(public));arrays=data_v2(public,'val')
            op=TorchXRD(task,dtype=torch.float32).to(device);axes=hard_axis(task)
            checkpoint=(root/'pilot_runs'/task/track/'2d_base/best.pt' if track=='blind' and not include_joint
                        else old/'runs'/task/track/'base/best.pt')
            adapter=JointAdapter(context,checkpoint)
            configs=[(kernel,schedule,steps) for kernel in plan['p2_kernels']
                     for schedule in plan['p2_schedules'] for steps in plan['p2_steps_diagnostic']]
            if track=='calibrated':configs=[c for c in configs if c[0]=='joint']
            for kernel,schedule,steps in configs:
                tag=f'{kernel}__{schedule}__s{steps}'
                output=root/'pilot_svgd_validation'/task/track/tag
                if (output/'metrics.json').exists():continue
                samples=[];seconds=0.
                for start in range(0,len(arrays['ids']),4):
                    b=make_batch(arrays,slice(start,start+4));u=draw(adapter,b,context,device)
                    counts=torch.tensor(b.counts[:,axes],dtype=torch.float32,device=device)
                    mask=torch.tensor(b.mask[:,axes],device=device);exposure=torch.tensor(b.exposure,dtype=torch.float32,device=device)
                    nu=torch.tensor(b.nuisance,dtype=torch.float32,device=device) if track=='calibrated' else None
                    synchronize(device);begin=time.perf_counter()
                    result,_=refine(op,u,counts,mask,exposure,nu,axis=op.axis[axes],steps=steps,
                        step_size=plan['p2_initial_step'],kernel_type=kernel,schedule=schedule)
                    synchronize(device);seconds+=time.perf_counter()-begin
                    samples.append(context.lower+result[...,:2].cpu().numpy()*(context.upper-context.lower))
                summarize_output(output,arrays,np.concatenate(samples),public,None,'val',dict(
                    iid=False,stage='pilot_svgd_calibration',kernel_type=kernel,schedule=schedule,steps=steps,
                    forward_calls=256*steps,checkpoint_sha256=file_hash(checkpoint),inference_seconds=seconds))
            candidates=[]
            for kernel,schedule,steps in configs:
                if steps!=10:continue
                tag=f'{kernel}__{schedule}__s{steps}'
                row=read_json(root/'pilot_svgd_validation'/task/track/tag/'metrics.json')['groups']['v2']
                coverage=row['coverage90']['mean']
                candidates.append(dict(tag=tag,kernel_type=kernel,schedule=schedule,steps=steps,
                    es=row['empirical_es']['mean'],coverage90=coverage,
                    coverage_gap=max(89.-coverage,coverage-91.,0.)))
            if track=='blind':chosen=min(candidates,key=lambda c:(c['coverage_gap'],c['es']))
            else:chosen=min(candidates,key=lambda c:c['es'])
            selections.append(dict(task=task,track=track,**chosen,
                target_feasible=chosen['coverage_gap']==0 if track=='blind' else None,
                selection_data='val128 only',proposal=('7d_base' if track=='blind' and include_joint else '2d_base'),
                step_size=.03,particles=256,forward_calls=2560,grid=candidates))
            write_json(root/'pilot_svgd_selection.partial.json',selections)

            # Point physics remains a single point submission. The perturbation
            # cloud is archived only as a deliberately non-posterior diagnostic.
            destination=root/'pilot_point_validation'/task/track
            if not (destination/'gd10/metrics.json').exists():
                from xrdbench.convnext import Adapter as PointAdapter
                point_ckpt=nas/'convnext_pilot_20261124/runs'/task/track/'seed0/best.pt'
                point_adapter=PointAdapter(context,point_ckpt);raw=[];refined=[];clouds=[];seconds=0.
                for start in range(0,len(arrays['ids']),4):
                    b=make_batch(arrays,slice(start,start+4));seeds=sample_seeds(b,0)
                    point=point_adapter.predict(b,256,seeds)['point'];raw.append(point)
                    center=(point-context.lower)/(context.upper-context.lower)
                    eps=np.stack([np.random.default_rng(rng_seed('point-perturb',int(s))).normal(0,.01,(256,2)) for s in seeds])
                    unit=np.clip(center[:,None]+eps,1e-6,1-1e-6)
                    if track=='blind':
                        nu0=np.stack([np.random.default_rng(rng_seed('p2-nuisance',int(s))).random((256,5)) for s in seeds])
                        unit=np.concatenate((unit,nu0),-1)
                    u=torch.tensor(unit,dtype=torch.float32,device=device)
                    counts=torch.tensor(b.counts[:,axes],dtype=torch.float32,device=device)
                    mask=torch.tensor(b.mask[:,axes],device=device);exposure=torch.tensor(b.exposure,dtype=torch.float32,device=device)
                    nu=torch.tensor(b.nuisance,dtype=torch.float32,device=device) if track=='calibrated' else None
                    synchronize(device);begin=time.perf_counter()
                    result,_=refine(op,u,counts,mask,exposure,nu,axis=op.axis[axes],steps=10,
                        step_size=.03,repulsion=False,schedule=chosen['schedule'])
                    synchronize(device);seconds+=time.perf_counter()-begin
                    cloud=context.lower+result[...,:2].cpu().numpy()*(context.upper-context.lower)
                    clouds.append(cloud);refined.append(np.median(cloud,axis=1))
                for mode,point in [('raw',np.concatenate(raw)),('gd10',np.concatenate(refined))]:
                    if not (destination/mode/'metrics.json').exists():
                        score_output(destination/mode,arrays,public,'val',dict(iid=False,method='point_'+mode,
                            forward_calls=0 if mode=='raw' else 2560,inference_seconds=seconds if mode=='gd10' else None),point=point)
                from xrdbench.io import save_npz
                save_npz(destination/'perturbation_cloud_diagnostic.npz',ids=arrays['ids'],samples=np.concatenate(clouds))
    write_json(root/'pilot_svgd_selection.json',selections)
    print(dict(event='SVGD_VALIDATION_COMPLETE',selections=selections),flush=True)


if __name__=='__main__':main()
