"""Matched-distribution metrics; particle ranks are diagnostics, not iid SBC."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.spatial.distance import pdist
from .api import make_context
from .io import manifest, load_targets, save_npz, write_json, file_hash, load_npz
from .metrics import point_metrics, posterior_metrics, cluster_ci
from .protocol import LEVELS

BOUND_ROUNDOFF_TOLERANCE = 1e-6  # Matches the frozen float32 NSF adapter contract.


@lru_cache(maxsize=16)
def _scoring_labels(public,split,private):
    # Dataset releases are immutable; only the scorer calls this after writing
    # predictions. Avoid reopening thousands of NAS target shards per method.
    labels=load_targets(public,split,private)
    lookup={str(x):i for i,x in enumerate(labels['ids'])}
    return labels,lookup


def align_truth(public, arrays, split, private=None):
    labels,lookup=_scoring_labels(str(public),split,None if private is None else str(private))
    return np.stack([labels['theta'][lookup[str(x)]] for x in arrays['ids']])


def distribution_metrics(samples, truth, context, ids, iid):
    unit=(samples-context.lower)/(context.upper-context.lower)
    if (not np.isfinite(samples).all() or np.any(unit < -BOUND_ROUNDOFF_TOLERANCE)
            or np.any(unit > 1+BOUND_ROUNDOFF_TOLERANCE)):
        raise ValueError('Nonfinite or out-of-prior posterior samples')
    point=np.median(samples,axis=1)
    out=point_metrics(point,truth,context.lower,context.upper)
    out['mre_percent']=out['absolute_relative_error'].mean(-1)*100
    p=posterior_metrics(samples,truth,context.lower,context.upper,ids)
    out.update({k:v for k,v in p.items() if k!='energy_score'})
    target=(truth-context.lower)/(context.upper-context.lower)
    out['empirical_es']=np.linalg.norm(unit-target[:,None],axis=-1).mean(1)-np.array([
        pdist(x).sum()/len(x)**2 for x in unit])
    if iid:out['official_iid_es']=p['energy_score']
    out['coverage90']=p['marginal_coverage_0.9'].mean(-1)*100
    out['width90']=p['interval_width_normalized_0.9'].mean(-1)*100
    return out


def score_output(destination, arrays, public, split, metadata, *, samples=None, point=None, private=None):
    destination=Path(destination)
    if (destination/'metrics.json').exists():raise FileExistsError('Completed score already exists')
    destination.mkdir(parents=True,exist_ok=True)
    fields={k:arrays[k] for k in ('ids','group_ids','condition')}
    prediction=dict(**fields)
    if samples is not None:prediction['samples']=samples
    if point is not None:prediction['point']=point
    prediction_path=destination/'predictions.npz'
    if prediction_path.exists():
        retained=load_npz(prediction_path)
        if set(retained)!=set(prediction) or any(not np.array_equal(retained[k],v) for k,v in prediction.items()):
            raise ValueError('Refusing to overwrite different retained prediction values')
    else:save_npz(prediction_path,**prediction)
    # Prediction bytes exist before scoring is allowed to open target labels.
    truth=align_truth(public,arrays,split,private)
    context=make_context(manifest(public))
    metadata=dict(metadata)
    if samples is not None:
        metrics=distribution_metrics(samples,truth,context,arrays['ids'],metadata['iid'])
        unit=(samples-context.lower)/(context.upper-context.lower)
        metadata.update(bound_roundoff_tolerance_prior_units=BOUND_ROUNDOFF_TOLERANCE,
            out_of_prior_coordinates=int(np.count_nonzero((unit<0)|(unit>1))),
            max_bound_excess_prior_units=float(max(0.,-unit.min(),unit.max()-1)),
            prediction_values_modified_by_scorer=False)
    else:
        metrics=point_metrics(point,truth,context.lower,context.upper)
        metrics['mre_percent']=metrics['absolute_relative_error'].mean(-1)*100
    save_npz(destination/'per_sample.npz',**fields,**metrics)
    domains=manifest(public)['config']['evaluation_domains']
    groups={'all':np.ones(len(truth),bool)}
    groups.update({name:np.isin(arrays['condition'],conditions) for name,conditions in domains.items()})
    groups.update({str(c):arrays['condition']==c for c in np.unique(arrays['condition'])})
    results={}
    for name,select in groups.items():
        if not select.any():continue
        row={key:cluster_ci(value[select],arrays['group_ids'][select])
             for key,value in metrics.items() if key in ('mre_percent','empirical_es','official_iid_es','coverage90','width90')}
        if samples is not None:
            row['coverage_curve']={str(level):{
                'mean_by_parameter':metrics[f'marginal_coverage_{level}'][select].mean(0).tolist(),
                'macro_cluster':cluster_ci(metrics[f'marginal_coverage_{level}'][select].mean(-1),arrays['group_ids'][select])}
                for level in LEVELS}
            ranks=metrics['sbc_rank'][select]
            bins=np.minimum(ranks*10//(samples.shape[1]+1),9)
            row['rank_histogram']=[np.bincount(bins[:,i],minlength=10).tolist() for i in range(ranks.shape[1])]
            row['rank_interpretation']='iid SBC diagnostic' if metadata['iid'] else 'dependent-particle rank diagnostic; no iid uniformity claim'
        results[name]=row
    result=dict(metadata=dict(**metadata,prediction_sha256=file_hash(destination/'predictions.npz')),groups=results)
    write_json(destination/'metrics.json',result)
    return result
