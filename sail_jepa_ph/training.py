"""PH transfer and outcome supervision on user-supplied normalized training batches."""
import torch
from torch.nn import functional as F

CHANNEL_WEIGHTS = (2., 2., 3., 1., 3., .75, .75, 1., .75, 1., .5, 1., .5)
CHANNEL_FLOORS = (.05, .05, .03, .03, .01, .2, .2, .1, .05, .05, .05, .02, .02)


def weighted_mean(values, valid):
    return values.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)


def robust_loss(error, scale, weights):
    normalized = error / scale
    loss = F.smooth_l1_loss(normalized, torch.zeros_like(normalized), reduction='none')
    return (loss * weights).sum(dim=-1) / weights.sum()


def physical_loss(model,b,forecast,scale,weights):
    # Identical weighting to base.physical_objective, reusing the PH rollout.
    with torch.no_grad():
        current=model.physics(model.encode(b.context))
    direct=model.physics(forecast.mean)
    now=robust_loss(current-b.physics_current,scale,weights).mean()
    target=b.physics_future
    pre=robust_loss(direct-target,scale,weights)
    inc=robust_loss(direct-current[:,None]+b.physics_current[:,None]-target,scale,weights)
    return .3*now+.35*weighted_mean(pre,b.low_valid)+.35*weighted_mean(inc,b.low_valid)


def transfer_loss(model, batch, scale):
    """Use training-only per-channel standard deviations, floored on 13 physical axes."""
    weights = scale.new_tensor(CHANNEL_WEIGHTS)
    scale = scale.maximum(scale.new_tensor(CHANNEL_FLOORS))
    objective, terms, forecast = model.loss(batch, return_prediction=True)
    physical = physical_loss(model, batch, forecast, scale, weights)
    return .35 * objective + 2. * physical, dict(terms, physical=physical)
