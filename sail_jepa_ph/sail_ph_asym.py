"""Regret-aware one-sided supervision for the training-only PH contrast probe."""
import torch
from torch.nn import functional as F
from .sail_ph_latentcost import gap_loss
from .sail_ph_pairrank import I,J,TAU

MAX_MULTIPLIER=4.

def regret_scale(truth,weight):
    """Call once on the eligible training pairs, before sampling minibatches."""
    gaps=(truth[:,I]-truth[:,J]).abs()[weight>0]
    if not len(gaps) or not torch.isfinite(gaps).all() or not (gaps>0).all():
        raise ValueError('Expected finite, non-tied training gaps')
    return float(gaps.double().quantile(.75))

def downside(predicted,observed,scale,q75):
    """Extra Huber term only when the true winner's predicted margin is too small."""
    if not (scale>0 and q75>0):
        raise ValueError('Require positive training scales')
    observed=observed.detach()
    severity=(observed.abs()/q75).clamp_max(MAX_MULTIPLIER)
    margin=observed.abs().clamp_max(TAU)
    shortfall=torch.relu(margin-observed.sign()*predicted)/scale
    return severity*F.smooth_l1_loss(shortfall,torch.zeros_like(shortfall),reduction='none')

def asymmetric_loss(out,physical,truth,weight,scale,q75):
    """Retain the original symmetric loss. Penalize harmful ranking errors separately."""
    estimate=physical.detach()+scale*out.double()
    extra=downside(estimate[:,I]-estimate[:,J],truth[:,I]-truth[:,J],scale,q75)
    return gap_loss(out,physical,truth,weight,scale)+(extra*weight).sum(1).mean()
