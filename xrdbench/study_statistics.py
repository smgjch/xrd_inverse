"""Separate seed variability, structure uncertainty, and paired multiplicity."""
import numpy as np
from scipy.stats import t as student_t
from .metrics import grouped_means,cluster_ci


def seed_structure_summary(values,groups):
    """values: [3 training seeds, observations], never concatenate draws."""
    values=np.asarray(values)
    if values.ndim!=2 or values.shape[0]!=3 or not np.isfinite(values).all():
        raise ValueError('Require three complete, finite seed metric vectors')
    means=np.array([grouped_means(row,groups).mean() for row in values])
    return dict(seed_means=means.tolist(),mean=float(means.mean()),
        seed_sample_sd=float(means.std(ddof=1)),
        fixed_seed_average_structure_ci=cluster_ci(values.mean(0),groups),
        per_seed_structure_ci=[cluster_ci(row,groups) for row in values])


def paired_seed_comparison(left,right,groups):
    delta=np.asarray(left)-np.asarray(right)
    result=seed_structure_summary(delta,groups)
    x=grouped_means(delta.mean(0),groups);n=len(x)
    if n<2:raise ValueError('Paired test needs at least two independent structures')
    se=x.std(ddof=1)/np.sqrt(n)
    if se==0:p=1. if x.mean()==0 else 0.
    else:p=float(2*student_t.sf(abs(x.mean()/se),n-1))
    result.update(p_value=p,test='two-sided paired structure t test; metrics averaged over fixed seeds')
    return result


def paired_pilot_comparison(left,right,groups):
    """Single-seed exploratory Pilot inference; no seed SD is manufactured."""
    delta=np.asarray(left)-np.asarray(right)
    x=grouped_means(delta,groups);n=len(x)
    if n<2:raise ValueError('Need two independent structures')
    se=x.std(ddof=1)/np.sqrt(n)
    p=(1. if x.mean()==0 else 0.) if se==0 else float(2*student_t.sf(abs(x.mean()/se),n-1))
    return dict(**cluster_ci(delta,groups),p_value=p,training_seeds=1,
        interpretation='exploratory Pilot comparison; no independent confirmation set')


def holm_adjust(p_values):
    p=np.asarray(p_values,dtype=float)
    if p.ndim!=1 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Invalid p values')
    order=np.argsort(p,kind='stable');adjusted=np.empty_like(p)
    adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return adjusted
