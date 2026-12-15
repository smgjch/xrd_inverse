"""Public-input inference shared by pilot OOD and frozen confirmation scoring."""
import importlib
from pathlib import Path
import time
import numpy as np
import torch
from .api import make_batch,sample_seeds
from .convnext import synchronize
from .physics_cvae import Adapter as JointAdapter
from .physics_data import hard_selection
from .particle_refinement import refine
from .protocol import rng_seed
from .torch_physics import TorchXRD


def adapter_for_spec(context,spec):
    cls=JointAdapter if spec['kind']=='physics_cvae' else getattr(importlib.import_module('xrdbench.'+spec['kind']),'Adapter')
    return cls(context,spec['checkpoint'])


def initial_particles(adapter,batch,context,device,n=256,inference_seed=0):
    seeds=sample_seeds(batch,inference_seed)
    hard=hard_selection(context.task,batch.mask,batch.exposure)
    if isinstance(adapter,JointAdapter) and hard.all():
        unit=adapter.predict_joint(batch,n,seeds)
    else:
        samples=adapter.predict(batch,n,seeds)['samples']
        unit=torch.tensor((samples-context.lower)/(context.upper-context.lower),dtype=torch.float32,device=device)
    if context.track=='blind' and unit.shape[-1]==2:
        nuisance=np.stack([np.random.default_rng(rng_seed('p2-nuisance',int(s))).random((n,5)) for s in seeds])
        unit=torch.cat((unit,torch.tensor(nuisance,dtype=torch.float32,device=device)),-1)
    return unit


def predict_modes(adapter,arrays,context,device,settings,modes=('raw','svgd10','gd10','topk'),batch_size=4,inference_seed=0):
    """Masks/design determine nuisance prior and physics axes, never condition IDs."""
    op=TorchXRD(context.task,dtype=torch.float32).to(device)
    outputs={mode:np.empty((len(arrays['ids']),256,2),dtype=np.float64) for mode in modes}
    timing={mode:0. for mode in modes};raw_seconds=0.;extra_calls={mode:0 for mode in modes}
    condition_cost={}
    # Condition partition is only an efficiency choice; parameters depend on
    # public masks/exposure. Each block's actual design is checked below.
    for condition in np.unique(arrays['condition']):
        indices=np.flatnonzero(arrays['condition']==condition)
        ct={mode:0. for mode in modes}
        condition_cost[str(condition)]=dict(rows=len(indices),seconds=ct)
        for start in range(0,len(indices),batch_size):
            synchronize(device);prep_start=time.perf_counter()
            selected=indices[start:start+batch_size];b=make_batch(arrays,selected)
            hard=hard_selection(context.task,b.mask,b.exposure)
            assert hard.all() or not hard.any(),'Mixed nuisance-prior designs in one block'
            axes=np.flatnonzero(b.mask.any(0))
            # No observations: likelihood is zero; one masked bin avoids
            # empty-tensor backend edge cases without adding information.
            if not len(axes):axes=np.array([0])
            counts=torch.tensor(b.counts[:,axes],dtype=torch.float32,device=device)
            mask=torch.tensor(b.mask[:,axes],device=device);exposure=torch.tensor(b.exposure,dtype=torch.float32,device=device)
            nu=torch.tensor(b.nuisance,dtype=torch.float32,device=device) if context.track=='calibrated' else None
            synchronize(device);prep_seconds=time.perf_counter()-prep_start
            synchronize(device);tick=time.perf_counter()
            unit=initial_particles(adapter,b,context,device,inference_seed=inference_seed)
            synchronize(device);base_seconds=time.perf_counter()-tick;raw_seconds+=base_seconds
            if 'raw' in modes:
                host_start=time.perf_counter()
                outputs['raw'][selected]=context.lower+unit[...,:2].cpu().numpy()*(context.upper-context.lower)
                seconds=base_seconds+time.perf_counter()-host_start
                timing['raw']+=seconds;ct['raw']+=seconds
            for mode in modes:
                if mode=='raw':continue
                synchronize(device);tick=time.perf_counter()
                if mode=='topk':
                    pool=initial_particles(adapter,b,context,device,n=2560,inference_seed=inference_seed)
                    values=[]
                    with torch.no_grad():
                        for offset in range(0,2560,128):
                            values.append(op.unit_nll(pool[:,offset:offset+128],counts[:,None],mask[:,None],exposure[:,None],
                                None if nu is None else nu[:,None],axis=op.axis[axes],hard=bool(hard.all())))
                        order=torch.cat(values,1).argsort(1)[:,:256]
                        refined=pool.gather(1,order[...,None].expand(-1,-1,pool.shape[-1]))
                    calls=2560
                else:
                    if mode not in ('svgd10','gd10'):raise ValueError(mode)
                    refined,_=refine(op,unit,counts,mask,exposure,nu,axis=op.axis[axes],steps=10,
                        step_size=settings['step_size'],repulsion=mode=='svgd10',
                        kernel_type=settings['kernel_type'],schedule=settings['schedule'],hard=bool(hard.all()))
                    calls=2560
                synchronize(device)
                outputs[mode][selected]=context.lower+refined[...,:2].cpu().numpy()*(context.upper-context.lower)
                seconds=time.perf_counter()-tick+(0 if mode=='topk' else base_seconds)+prep_seconds
                timing[mode]+=seconds;ct[mode]+=seconds
                extra_calls[mode]+=calls*len(selected)
            if start%128==0:
                print(dict(event='research_inference',condition=str(condition),rows=start+len(selected),total=len(indices)),flush=True)
    return outputs,dict(end_to_end_inference_seconds=timing,raw_proposal_seconds=raw_seconds,
        physical_forward_samples=extra_calls,score_and_io_included=False,
        condition_cost=condition_cost,model_and_operator_loading_included=False,
        physical_input_preparation_included=True,first_call_warmup_included=True,
        forward_budget_scope='2560 likelihood evaluations; any physics-feedback encoder forwards are additional proposal cost')


def predict_point_physics(adapter,arrays,context,device,settings,batch_size=4):
    """A single point after 256 perturbed starts and GD10; cloud is diagnostic."""
    op=TorchXRD(context.task,dtype=torch.float32).to(device)
    raw=np.empty((len(arrays['ids']),2));medians=np.empty_like(raw)
    cloud=np.empty((len(raw),256,2));timing=dict(raw=0.,gd10=0.);condition_cost={}
    for condition in np.unique(arrays['condition']):
        indices=np.flatnonzero(arrays['condition']==condition)
        ct=dict(raw=0.,gd10=0.);condition_cost[str(condition)]=dict(rows=len(indices),seconds=ct)
        for start in range(0,len(indices),batch_size):
            selected=indices[start:start+batch_size];b=make_batch(arrays,selected);seeds=sample_seeds(b,0)
            hard=hard_selection(context.task,b.mask,b.exposure);assert hard.all() or not hard.any()
            axes=np.flatnonzero(b.mask.any(0))
            if not len(axes):axes=np.array([0])
            synchronize(device);tick=time.perf_counter()
            point=adapter.predict(b,256,seeds)['point'];synchronize(device)
            raw[selected]=point;raw_seconds=time.perf_counter()-tick;timing['raw']+=raw_seconds
            ct['raw']+=raw_seconds
            tick=time.perf_counter()
            center=(point-context.lower)/(context.upper-context.lower)
            eps=np.stack([np.random.default_rng(rng_seed('point-perturb',int(s))).normal(0,.01,(256,2)) for s in seeds])
            u=np.clip(center[:,None]+eps,1e-6,1-1e-6)
            if context.track=='blind':
                nuisance=np.stack([np.random.default_rng(rng_seed('p2-nuisance',int(s))).random((256,5)) for s in seeds])
                u=np.concatenate((u,nuisance),-1)
            tensors=[torch.tensor(x,dtype=torch.float32,device=device) for x in (u,b.counts[:,axes],b.exposure)]
            nu=torch.tensor(b.nuisance,dtype=torch.float32,device=device) if context.track=='calibrated' else None
            refined,_=refine(op,tensors[0],tensors[1],torch.tensor(b.mask[:,axes],device=device),tensors[2],nu,
                axis=op.axis[axes],steps=10,step_size=settings['step_size'],repulsion=False,
                schedule=settings['schedule'],hard=bool(hard.all()))
            synchronize(device)
            cloud[selected]=context.lower+refined[...,:2].cpu().numpy()*(context.upper-context.lower)
            medians[selected]=np.median(cloud[selected],axis=1)
            seconds=time.perf_counter()-tick+raw_seconds
            timing['gd10']+=seconds;ct['gd10']+=seconds
    return dict(raw=raw,gd10=medians),cloud,dict(end_to_end_inference_seconds=timing,
        physical_forward_samples=dict(raw=0,gd10=2560*len(raw)),score_and_io_included=False,
        condition_cost=condition_cost,model_and_operator_loading_included=False,first_call_warmup_included=True)
