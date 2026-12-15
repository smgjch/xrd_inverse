import numpy as np
import torch
from xrdbench.api import make_context
from xrdbench.protocol import snapshot,AXIS,HARD_WINDOWS
from xrdbench.study_inference import predict_modes,predict_point_physics


def test_ood_refinement_uses_public_design_prior_and_fixed_budget(monkeypatch):
    from xrdbench import study_inference as module
    cfg=snapshot('rutile','blind','smoke','v0.1+v0.2')
    context=make_context(dict(config=cfg,dataset_id='test'))
    mask=np.ones((2,len(AXIS)),bool);mask[0]=False
    for lo,hi in next(iter(HARD_WINDOWS['rutile'].values())):
        mask[0]|=(AXIS>=lo)&(AXIS<=hi)
    arrays=dict(ids=np.array(['hard','old']),group_ids=np.array(['g1','g2']),
        condition=np.array(['design1','design2']),counts=mask.astype(int),mask=mask,
        exposure=np.array([100.,100.]),nuisance=np.full((2,5),np.nan),nuisance_known=np.zeros(2,bool))
    class Adapter:
        def predict(self,b,n,seeds):
            return dict(samples=np.broadcast_to((context.lower+context.upper)/2,(len(b.ids),n,2)).copy())
    calls=[]
    def fake_refine(op,u,*args,**kw):
        calls.append(dict(hard=kw['hard'],steps=kw['steps'],shape=tuple(u.shape)))
        return u,{}
    monkeypatch.setattr(module,'refine',fake_refine)
    result,cost=predict_modes(Adapter(),arrays,context,torch.device('cpu'),
        dict(step_size=.03,kernel_type='block_product',schedule='constant'),modes=('raw','svgd10'))
    assert [x['hard'] for x in calls]==[True,False]
    assert all(x['shape']==(1,256,7) and x['steps']==10 for x in calls)
    assert cost['physical_forward_samples']['svgd10']==5120
    np.testing.assert_array_equal(result['raw'],result['svgd10'])


def test_point_refinement_submits_one_point_not_a_posterior(monkeypatch):
    from xrdbench import study_inference as module
    context=make_context(dict(config=snapshot('rutile','blind','smoke','v0.1+v0.2'),dataset_id='x'))
    arrays=dict(ids=np.array(['x']),group_ids=np.array(['g']),condition=np.array(['old']),
        counts=np.zeros((1,len(AXIS)),int),mask=np.zeros((1,len(AXIS)),bool),exposure=np.array([100.]),
        nuisance=np.full((1,5),np.nan),nuisance_known=np.zeros(1,bool))
    class Adapter:
        def predict(self,b,n,seeds):return dict(point=((context.lower+context.upper)/2)[None])
    def no_move(op,u,*args,**kwargs):
        assert u.shape==(1,256,7) and kwargs['steps']==10 and kwargs['repulsion'] is False
        return u,{}
    monkeypatch.setattr(module,'refine',no_move)
    points,cloud,cost=predict_point_physics(Adapter(),arrays,context,torch.device('cpu'),
        dict(step_size=.03,schedule='constant'))
    assert points['raw'].shape==points['gd10'].shape==(1,2)
    np.testing.assert_array_equal(points['gd10'],np.median(cloud,axis=1))
    assert cost['physical_forward_samples']['gd10']==2560
