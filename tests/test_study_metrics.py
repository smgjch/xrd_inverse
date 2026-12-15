from types import SimpleNamespace
import numpy as np
import pytest
from xrdbench.study_metrics import distribution_metrics
from examples.evaluate_physics_exploration import evaluate_samples


def test_empirical_score_matches_frozen_definition_and_iid_is_separate():
    rng=np.random.default_rng(15)
    context=SimpleNamespace(lower=np.array([2.,4.]),upper=np.array([4.,5.]))
    draws=context.lower+rng.random((7,256,2))*(context.upper-context.lower)
    truth=context.lower+rng.random((7,2))*(context.upper-context.lower)
    ids=np.array([str(i) for i in range(7)])
    for iid in (True,False):
        old=evaluate_samples(draws,truth,context.lower,context.upper,ids,iid=iid)
        new=distribution_metrics(draws,truth,context,ids,iid)
        for key in old:np.testing.assert_allclose(new[key],old[key],atol=1e-14)
        assert ('official_iid_es' in new)==iid
        assert set(f'marginal_coverage_{x}' for x in (.5,.8,.9,.95))<=new.keys()


def test_float32_spline_roundoff_is_retained_but_real_support_violations_fail():
    context=SimpleNamespace(lower=np.array([2.,4.]),upper=np.array([4.,5.]))
    draws=np.full((1,256,2),.5)
    draws[0,0,0]=1+3.576278684e-7  # Observed three-ulp NSF endpoint excess.
    samples=context.lower+draws*(context.upper-context.lower)
    original=samples.copy();truth=np.array([[3.,4.5]]);ids=np.array(['roundoff'])
    result=distribution_metrics(samples,truth,context,ids,True)
    np.testing.assert_array_equal(samples,original)
    assert result['sample_out_of_prior_fraction'][0]==1/256
    np.testing.assert_allclose(result['official_iid_es'],
        evaluate_samples(samples,truth,context.lower,context.upper,ids,iid=True)['official_iid_es'])
    for bad in (1.001,np.nan,np.inf):
        invalid=original.copy();invalid[0,0,0]=context.lower[0]+bad*(context.upper[0]-context.lower[0])
        with pytest.raises(ValueError):distribution_metrics(invalid,truth,context,ids,True)
