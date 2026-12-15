import numpy as np
from xrdbench.study_statistics import holm_adjust,seed_structure_summary,paired_seed_comparison
from xrdbench.posterior_geometry import geometry_metrics


def test_seed_uncertainty_keeps_structure_clusters_and_known_holm_values():
    x=np.array([[1,3,7],[2,4,8],[3,5,9.]])
    result=seed_structure_summary(x,np.array(['a','a','b']))
    np.testing.assert_allclose(result['seed_means'],[4.5,5.5,6.5])
    assert result['seed_sample_sd']==1.
    assert result['fixed_seed_average_structure_ci']['n_independent_structures']==2
    np.testing.assert_allclose(holm_adjust([.01,.04,.03]),[.03,.06,.06])
    assert paired_seed_comparison(x,x,['a','a','b'])['p_value']==1.


def test_reference_geometry_identifies_collapse_along_ridge():
    t=np.linspace(-1,1,256)
    ref=np.stack((t,t+.01*np.sin(17*t)),-1)[None]
    equal=geometry_metrics(ref,ref,np.zeros(2),np.ones(2))
    assert abs(equal['energy_distance'][0])<1e-12
    np.testing.assert_allclose(equal['ridge_variance_ratio'],1)
    collapsed=np.broadcast_to(ref.mean(1,keepdims=True),ref.shape)
    result=geometry_metrics(collapsed,ref,np.zeros(2),np.ones(2))
    assert result['energy_distance'][0]>.1
    assert result['ridge_variance_ratio'][0]<1e-10
