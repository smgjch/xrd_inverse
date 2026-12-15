"""Public no-signal wrapper, with an explicitly heuristic zero-count trigger.

No observed bins implies a constant likelihood. Observed zeros generally do
not: exp(-sum(mu)) still depends on parameters. The latter switch follows the
study's requested robustness rule and is not labelled exact Bayes inference.
"""
from dataclasses import fields
import numpy as np
from .api import ObservationBatch


def fallback_reasons(batch):
    empty = ~batch.mask.any(axis=1)
    zero = np.where(batch.mask,batch.counts,0).sum(axis=1,dtype=np.uint64)==0
    return dict(empty_mask=empty, observed_zero_counts=zero & ~empty, triggered=empty | zero)


def uniform_samples(context, seeds, n_samples=256):
    return np.stack([np.random.default_rng(int(s)).uniform(context.lower,context.upper,
        size=(n_samples,len(context.lower))) for s in seeds])


def apply_public_fallback(batch, samples, context, seeds):
    reason=fallback_reasons(batch);out=np.array(samples,copy=True)
    if reason['triggered'].any():
        out[reason['triggered']]=uniform_samples(context,seeds[reason['triggered']],samples.shape[1])
    return out,reason


class PublicFallback:
    def __init__(self, adapter, context):
        self.adapter,self.context=adapter,context

    def synchronize(self):
        self.adapter.synchronize()

    def predict(self, batch, n_samples, seeds):
        reason=fallback_reasons(batch);sel=~reason['triggered']
        result=np.empty((len(seeds),n_samples,len(self.context.lower)))
        if sel.any():
            sub=ObservationBatch(**{f.name:getattr(batch,f.name)[sel] for f in fields(batch)})
            result[sel]=self.adapter.predict(sub,n_samples,seeds[sel])['samples']
        if (~sel).any():result[~sel]=uniform_samples(self.context,seeds[~sel],n_samples)
        return dict(samples=result)
