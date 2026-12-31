"""Differential command readout. PH feature extraction and the controller are unchanged."""
from typing import NamedTuple
import torch
from torch.nn import functional as F
from .sail_ph_residual import PhysicalResidual

CAP = .12
TAU = .024
TOL = 1.e-6
BAND = (.018, .025)
I, J = torch.triu_indices(9, 9, 1)


class PairReadout(PhysicalResidual):
    """Same 199-32-16-1 head. A common shift of all actions is unidentifiable."""
    def forward(self, x):
        out = super().forward(x).double()
        return out - out.mean(1, keepdim=True)


def normalized(commands):
    lo, hi = commands.amin(1, keepdim=True), commands.amax(1, keepdim=True)
    if commands.shape[1:] != (9, 2) or not (hi > lo).all():
        raise ValueError("Nine commands spanning both axes are required")
    return (2*commands - (hi + lo)) / (hi - lo)


class Batch(NamedTuple):
    basis: torch.Tensor
    inverse: torch.Tensor
    physical: torch.Tensor
    sign: torch.Tensor
    weight: torch.Tensor

    def rows(self, idx):
        return Batch(*(k[idx] for k in self))


@torch.no_grad()
def prepare(coords, physical, truth):
    """Filter using only nominal costs and geometry. Labels resolve signs and ties."""
    if coords.shape != (physical.shape[0], 9, 2) or physical.shape != truth.shape or physical.shape[1] != 9:
        raise ValueError("Expected matched complete 3 x 3 grids")
    if not all(torch.isfinite(y).all() for y in (physical, truth, coords)) or coords.abs().max() > 1.000001:
        raise ValueError("Inputs must be finite and in physical grid bounds")
    x, y = coords.double().unbind(-1)
    design = torch.stack((torch.ones_like(x), x, y, x*x, x*y, y*y), -1)
    bt = design.transpose(1, 2)
    normal = bt @ design
    normal[:, -1, -1] += .06  # ridge on twice the pure flap curvature
    inv = torch.linalg.solve(normal, bt)
    p, t = physical.double(), truth.double()
    best = p.argmin(1)
    at = torch.arange(len(best))
    gap = p - p[at, best, None]
    # Hölder bounds for the L1 budget. Necessary conditions only, not a feasibility proof.
    reachable = gap <= CAP * (design-design[at, best, None]).abs().amax(2)
    competitive = (p[:, I]-p[:, J]).abs() <= CAP * (design[:, I]-design[:, J]).abs().amax(2)
    mask = reachable[:, I] & reachable[:, J] & competitive
    diff = t[:, I]-t[:, J]
    mask &= diff.abs() > TOL
    max_gap = torch.maximum(gap[:, I], gap[:, J])
    weights = mask.double() / (1. + max_gap/TAU)
    weights /= weights.sum(1, keepdim=True).clamp_min(1.e-15)
    return Batch(design, inv, p, diff.sign(), weights)


def correction(raw, batch):
    """Batched controller surrogate for training. Test replay uses the independent production fit."""
    centered = raw.double()-raw.double().mean(1, keepdim=True)
    co = (batch.inverse @ centered.unsqueeze(-1)).squeeze(-1)
    _, u, v, a, b, c = co.unbind(1)
    # Positive part of H = [[2a,b],[b,2c]], with finite gradients at repeated eigenvalues.
    rad = torch.linalg.vector_norm(torch.stack((a-c, b), 1), dim=1)
    lo, hi = a+c-rad, a+c+rad
    fac = hi.clamp_min(0) / (2*rad).clamp_min(1.e-15)
    aa = torch.where(lo >= 0, a, fac*(a-lo/2))
    bb = torch.where(lo >= 0, b, fac*b)
    cc = torch.where(lo >= 0, c, fac*(c-lo/2))
    coef = torch.stack((torch.zeros_like(u), u, v, aa, bb, cc), dim=1)
    cost = (batch.basis @ coef.unsqueeze(-1)).squeeze(-1)
    err = (cost-centered).std(1, correction=0)
    scale = (coef.abs().sum(1)/CAP).clamp_min(1.)
    active = (err <= .02) & (coef.abs().amax(1) >= 1.e-7)
    return cost*(active.double()/scale)[:, None]


def pair_loss(applied, batch):
    """Positive sign means i costs more than j. Each informative state gets one vote."""
    total = batch.physical + applied
    margin = batch.sign * (total[:, I]-total[:, J]) / TAU
    weight = batch.weight
    return (F.softplus(-margin)*weight).sum() / (weight.sum(1)>0).sum().clamp_min(1)


def objective(raw, batch, penalty):
    return pair_loss(correction(raw, batch), batch) + penalty*(raw/TAU).square().mean()
