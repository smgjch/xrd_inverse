"""Runtime gate for the explicitly enabled 910B4 fallback, without a fitted model."""
import argparse
import numpy as np
import torch
from xrdbench.convnext import set_device,ModelConfig
from xrdbench.torch_physics import TorchXRD
from xrdbench.physics_data import hard_axis
from xrdbench.particle_refinement import refine
from xrdbench.physics_cvae import PhysicsCVAE
from xrdbench.gradient_diagnostics import gradient_probe
from xrdbench.io import write_json

p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
torch.set_num_threads(4);device=set_device('npu:0');torch.manual_seed(42)
results=[]
for task in ('rutile','zno'):
    cpu=TorchXRD(task,dtype=torch.float32);npu=TorchXRD(task,dtype=torch.float32).to(device)
    axes=hard_axis(task)
    for dim in (2,7):
        u=.1+.8*torch.rand(1,16,dim)
        nu=torch.tensor([[.3,0.,1.,.01,0.]]) if dim==2 else None
        center=u[:,:1]
        theta=cpu.lower+center[...,:2]*(cpu.upper-cpu.lower)
        from xrdbench.torch_physics import nuisance_from_unit
        nuisance=nu[:,None] if nu is not None else nuisance_from_unit(center[...,2:])
        mu=cpu(theta,nuisance,torch.tensor([[300.]]),axis=cpu.axis[axes])[:,0]
        counts=mu.round();mask=torch.ones_like(counts,dtype=torch.bool);exposure=torch.tensor([300.])
        dnu=None if nu is None else nu.to(device)
        kernel='block_product' if dim==7 else 'joint'
        x,_=refine(cpu,u,counts,mask,exposure,nu,axis=cpu.axis[axes],steps=5,kernel_type=kernel,schedule='inverse_sqrt_10')
        y,_=refine(npu,u.to(device),counts.to(device),mask.to(device),exposure.to(device),dnu,
            axis=npu.axis[axes],steps=5,kernel_type=kernel,schedule='inverse_sqrt_10')
        torch.testing.assert_close(x,y.cpu(),atol=3e-4,rtol=3e-4)
        results.append(dict(task=task,dim=dim,max_trajectory_difference=float((x-y.cpu()).abs().max())))
cfg=ModelConfig(dims=(8,16),depths=(1,1),pool_bins=4,head_dim=32,dropout=0,drop_path=0)
model=PhysicsCVAE('rutile','blind',model_config=cfg).to(device)
axes=torch.arange(1200,1210,device=device)
batch=(torch.randn(2,3,4096),torch.randn(2,7),torch.full((2,2),.5),torch.ones(2,10),
       torch.ones(2,10,dtype=torch.bool),torch.full((2,),300.),torch.tensor([[.3,0.,1.,.01,0.]]).repeat(2,1))
before=torch.npu.get_rng_state(device).clone();diagnostics=gradient_probe(model,batch,axes,.01,1,components=(16,64))
assert torch.equal(before,torch.npu.get_rng_state(device))
assert all(p.grad is None for p in model.parameters())
result=dict(passed=True,hardware=torch.npu.get_device_name(0),trajectory=results,gradient_probe=diagnostics,
            training_steps=0,validation_observations=0)
write_json(a.output,result);print(dict(event='B4_GATE_PASSED',hardware=result['hardware'],trajectory=results),flush=True)
