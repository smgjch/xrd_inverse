"""Empirical distances and reference-defined ridge projections in prior units."""
import numpy as np
from scipy.spatial.distance import pdist,cdist
from scipy.stats import wasserstein_distance


def geometry_metrics(samples,reference,lower,upper):
    if samples.ndim!=3 or reference.ndim!=3 or samples.shape[0]!=reference.shape[0]:
        raise ValueError('Aligned [observations, particles, 2] arrays required')
    x=(samples-lower)/(upper-lower);y=(reference-lower)/(upper-lower)
    rows=[]
    for a,b in zip(x,y):
        ev,v=np.linalg.eigh(np.cov(b.T));order=np.argsort(ev)[::-1];ev=ev[order];v=v[:,order]
        pa,pb=a@v,b@v
        rows.append(dict(energy_distance=2*cdist(a,b).mean()-2*pdist(a).sum()/len(a)**2-2*pdist(b).sum()/len(b)**2,
            reference_anisotropy=ev[0]/max(ev[1],1e-12),
            ridge_wasserstein=wasserstein_distance(pa[:,0],pb[:,0]),
            transverse_wasserstein=wasserstein_distance(pa[:,1],pb[:,1]),
            ridge_variance_ratio=np.var(pa[:,0],ddof=1)/max(ev[0],1e-12),
            transverse_variance_ratio=np.var(pa[:,1],ddof=1)/max(ev[1],1e-12)))
    return {key:np.array([r[key] for r in rows]) for key in rows[0]}
