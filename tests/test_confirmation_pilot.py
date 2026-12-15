import numpy as np
import torch
from xrdbench.convnext import ModelConfig
from xrdbench.cvae import ConditionalCVAE
from xrdbench.physics_cvae import PhysicsCVAE
from xrdbench.gradient_diagnostics import gradient_probe


def test_blind_2d_continuation_is_original_family():
    torch.manual_seed(31)
    cfg=ModelConfig(dims=(8,16),depths=(1,1),pool_bins=4,head_dim=32,dropout=0,drop_path=0)
    original=ConditionalCVAE(cfg).eval()
    new=PhysicsCVAE('rutile','blind',model_config=cfg,joint=False).eval()
    new.initialize({'state_dict':original.state_dict()})
    x=torch.randn(2,3,4096);md=torch.randn(2,7);base=torch.randn(2,256,10)
    torch.testing.assert_close(original.sample_from_base(base,x,md),
        new.cvae.sample_from_base(base,new.encoder(x,md)),rtol=0,atol=0)
    assert not any('nuisance_net' in name for name,_ in new.named_parameters())


def test_probe_restores_rng_and_does_not_accumulate_gradients():
    torch.set_num_threads(1);torch.manual_seed(4)
    cfg=ModelConfig(dims=(8,16),depths=(1,1),pool_bins=4,head_dim=32,dropout=0,drop_path=0)
    model=PhysicsCVAE('rutile','calibrated',model_config=cfg)
    axes=torch.arange(1200,1210)
    batch=(torch.randn(2,3,4096),torch.randn(2,7),torch.full((2,2),.5),
           torch.ones(2,10),torch.ones(2,10,dtype=torch.bool),torch.full((2,),300.),
           torch.tensor([[.3,0.,1.,.01,0.]]).repeat(2,1))
    rng=torch.get_rng_state().clone()
    result=gradient_probe(model,batch,axes,.01,1,components=(2,4))
    assert torch.equal(rng,torch.get_rng_state()) and model.training
    assert all(p.grad is None for p in model.parameters())
    assert all(np.isfinite(row['groups']['all']['norms']['weighted_nll']) for row in result)
    assert result[0]['coefficient']==.002
