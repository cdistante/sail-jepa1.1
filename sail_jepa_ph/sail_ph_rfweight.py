"""Training-only ablation of the realized-cost multiplier on PH Pairwise."""
import torch
from .sail_ph_pairrank import I, J
from .sail_ph_pairweight import cost_weighted


@torch.no_grad()
def actuator_weights(batch, truth, stats, mode='differential'):
    """Retain the original joint pool and never change inference or pair eligibility."""
    if mode not in ('differential', 'rudder_only'):
        raise ValueError('Specify differential or rudder_only')
    weighted = cost_weighted(batch,truth,stats)
    xy = batch.basis[...,1:3]
    rudder,flap = (xy[:,I]!=xy[:,J]).unbind(2)
    # Primary isolates flap-only weighting. The diagnostic also restores mixed pairs.
    extra = rudder if mode=='differential' else rudder & ~flap
    w = torch.where(extra, weighted.weight, batch.weight)
    if not torch.equal(w>0,batch.weight>0):
        raise ValueError('Comparison set changed')
    return batch._replace(weight=w)
