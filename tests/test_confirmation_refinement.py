from types import SimpleNamespace
import numpy as np
import torch
from xrdbench.api import ObservationBatch
from xrdbench.particle_refinement import stein_field
from xrdbench.public_fallback import PublicFallback, fallback_reasons


def test_block_kernel_repulsion_preserves_center_and_expands_particles():
    points=torch.tensor([[[-1.5]*7,[-.5]*7,[.5]*7,[1.5]*7]],dtype=torch.float64)
    velocity=stein_field(points,torch.zeros_like(points),kernel_type='block_product')
    torch.testing.assert_close(velocity.sum(1),torch.zeros((1,7),dtype=torch.float64))
    assert (points*velocity).sum()>0
    shifted=points+torch.arange(7,dtype=torch.float64)
    torch.testing.assert_close(stein_field(shifted,torch.zeros_like(points),kernel_type='block_product'),velocity)


def test_fallback_uses_only_public_data_and_keeps_nonempty_zero_distinct():
    b=ObservationBatch(ids=np.array(['empty','zero','signal']),counts=np.array([[7,9],[0,0],[1,0]]),
        mask=np.array([[False,False],[True,True],[True,True]]),exposure=np.ones(3),
        nuisance=np.full((3,5),np.nan),nuisance_known=np.zeros(3,bool))
    context=SimpleNamespace(lower=np.array([1.,2.]),upper=np.array([3.,4.]))
    class Sentinel:
        def predict(self,batch,n_samples,seeds):
            assert batch.ids.tolist()==['signal']
            return {'samples':np.full((1,n_samples,2),2.5)}
    result=PublicFallback(Sentinel(),context).predict(b,256,np.array([1,2,3]))['samples']
    assert np.all(result[2]==2.5)
    assert np.all(result[:2]>=context.lower) and np.all(result[:2]<=context.upper)
    reasons=fallback_reasons(b)
    assert reasons['empty_mask'].tolist()==[True,False,False]
    assert reasons['observed_zero_counts'].tolist()==[False,True,False]
    np.testing.assert_array_equal(result,PublicFallback(Sentinel(),context).predict(b,256,np.array([1,2,3]))['samples'])
