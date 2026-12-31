"""Training-only Fossen gap weights for the original single-output PH Pairwise readout."""
import torch
from .sail_ph_pairrank import I,J

WEIGHT_CAP = 5.


def memberships(angles):
    """Equality classes for each actual actuator angle, independent of row order."""
    if angles.ndim != 3 or angles.shape[1:] != (9, 2) or not angles.isfinite().all():
        raise ValueError("Expected complete finite nine-command grids")
    same = angles[:, :, None, :] == angles[:, None, :, :]
    if not (same.sum(2) == 3).all() or not (same.all(-1).sum(2) == 1).all():
        raise ValueError("Expected a complete Cartesian product with three levels on each axis")
    return same


@torch.no_grad()
def groups(b):
    same = memberships(b.basis[...,1:3])[:, I, J]
    masks = (same[...,1],same[...,0],~same.any(2))
    pool = []
    for keep in masks:
        w = b.weight * keep
        pool.append(w/w.sum(1,keepdim=True).clamp_min(1.e-15))
    return pool


@torch.no_grad()
def training_scale(b, truth):
    """Fit one cost unit and three mean factors on training states only."""
    gap = (truth[:,I]-truth[:,J]).abs().double()
    if not torch.isfinite(gap).all() or not (b.weight>0).any():
        raise ValueError('Missing finite competitive training pairs')
    scale = float(torch.quantile(gap[b.weight>0],.75))
    if scale <= 0.:
        raise ValueError('Positive training scale required')
    cost = 1.+(gap/scale).clamp_max(WEIGHT_CAP-1.)
    means = []
    for w in groups(b):
        live = w.sum(1)>0
        if not live.any(): raise ValueError('Missing informative training group')
        means.append(float((w*cost).sum(1)[live].mean()))
    return dict(scale=scale,means=means)


@torch.no_grad()
def cost_weighted(batch, truth, stats):
    """Apply the prior bounded multiplier to each existing comparison, without regrouping."""
    if truth.shape!=batch.physical.shape or not torch.isfinite(truth).all():
        raise ValueError('Expected finite, matched realized costs')
    if not (stats['scale']>0 and len(stats['means'])==3 and min(stats['means'])>0):
        raise ValueError('A positive training scale and three divisors are required')
    xy=batch.basis[...,1:3]
    change=xy[:,I]!=xy[:,J]
    if not change.any(2).all():
        raise ValueError('Duplicate commands are not eligible')
    # 0 = rudder, 1 = flap, 2 = both. Keep the original joint pool per grid.
    category=change[...,0].long()+2*change[...,1].long()-1
    means=batch.weight.new_tensor(stats['means'])[category]
    cost=1.+((truth[:,I]-truth[:,J]).abs().double()/stats['scale']).clamp_max(WEIGHT_CAP-1.)
    weights=(batch.weight*cost)/means
    if not torch.isfinite(weights).all() or not torch.equal(weights>0,batch.weight>0):
        raise ValueError('Invalid pair support')
    return batch._replace(weight=weights)
