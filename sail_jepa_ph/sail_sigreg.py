"""Training-only alternatives to the two VICReg-style terms in frozen SAIL-JEPA v1.

Balestriero & LeCun, arXiv:2511.08544 (official MINIMAL.md quadrature).
Wu, Balestriero & Levine, arXiv:2606.02572, Eqs. 1–7 (mean reductions).
Models retain the original v1 prediction, EMA and task losses.
"""
from dataclasses import replace
from math import isfinite
import torch
from torch.nn import functional as F
from .sail_jepa import SailJEPA, _masked_mean


def unit_directions(z, generator, count=256):
    directions = torch.randn(z.size(1), count, device=z.device, dtype=z.dtype, generator=generator)
    return F.normalize(directions, dim=0)


def sigreg(z, directions):
    """Mean sliced Epps–Pulley statistic, z [batch, dim], directions [dim, slices]."""
    if z.ndim != 2 or directions.ndim != 2 or z.size(0) < 2:
        raise ValueError("Expected a feature matrix with at least two rows and a direction matrix")
    # Integrand is even. Positive half of [-3, 3], 17 nodes including zero.
    t = torch.linspace(0., 3., 17, device=z.device, dtype=z.dtype)
    normal_cf = torch.exp(-.5 * t.square())
    phases = (z @ directions).unsqueeze(-1) * t
    distance = (phases.cos().mean(0) - normal_cf).square() + phases.sin().mean(0).square()
    return (2 * z.shape[0]) * torch.trapezoid(distance * normal_cf, t, dim=-1).mean()


def visreg(z, directions):
    """VISReg adaptation. Unit scale, shape and center coefficients, midpoint quantiles."""
    if z.ndim != 2 or directions.ndim != 2 or z.size(0) < 2:
        raise ValueError("Expected a feature matrix with at least two rows and a direction matrix")
    n = len(z)
    mu = z.mean(0)
    centered = z - mu
    sigma = centered.std(0, correction=1)
    normalized = centered / (sigma.detach() + 1e-4)
    q = torch.special.ndtri((torch.arange(n, device=z.device, dtype=z.dtype) + .5) / n)
    quantiles = (normalized @ directions).sort(dim=0).values
    shape = (quantiles - q[:, None]).square().mean()
    return (1. - sigma).square().mean() + shape + mu.square().mean()


class RegularizedSailJEPA(SailJEPA):
    """Replace variance/covariance only. The RNG and the objectives are training-only."""

    def __init__(self, config, kind, weight, sketch_seed):
        if kind not in ('sigreg', 'visreg', 'noreg') or not isfinite(weight) or weight < 0:
            raise ValueError("Invalid regularizer")
        if (kind == 'noreg') != (weight == 0):
            raise ValueError("Use noreg with zero coefficient for the unregularized control")
        super().__init__(replace(config, variance_weight=0., covariance_weight=0.))
        self.kind, self.weight, self.sketch_seed = kind, weight, sketch_seed
        self._generators = {}

    def _penalty(self, z):
        if self.kind == 'noreg':
            return z.new_zeros(())
        if z.device not in self._generators:
            self._generators[z.device] = torch.Generator(device=z.device).manual_seed(self.sketch_seed)
        directions = unit_directions(z, self._generators[z.device])
        return (sigreg if self.kind == 'sigreg' else visreg)(z, directions)

    def loss(self, batch):
        # Same inputs, reductions and order as v1. The equality test compares
        # the complete objective and all gradients at zero regularization.
        cfg = self.config
        z = self.encode(batch.context)
        with torch.no_grad():
            future = self.encode(batch.low_target, target=True)
            goal = self.target_upper_encoder(self.encode(batch.tactical_target, target=True))
        pred, rec, kl, nll = self.low_predictor.training_terms(z, batch.actions, future)
        tactic = self.tactical(z, batch.route_context, batch.tactical_horizon_seconds)
        physical = F.smooth_l1_loss(self.physics(pred.mean), batch.physics_future, reduction='none')
        subgoal = F.smooth_l1_loss(tactic.subgoal, batch.tactical_subgoal, reduction='none')
        m = {
            'variational_reconstruction': _masked_mean(rec, batch.low_valid),
            'variational_kl': _masked_mean(kl, batch.low_valid),
            'prior_nll': _masked_mean(nll, batch.low_valid),
            'physics_current': F.smooth_l1_loss(self.physics(z), batch.physics_current),
            'physics_future': _masked_mean(physical.mean(-1), batch.low_valid),
            'tactical_embedding': _masked_mean((tactic.latent - goal).square().mean(-1), batch.tactical_valid),
            'tactical_subgoal': _masked_mean(subgoal.mean(-1), batch.tactical_valid),
            'reg_low': self._penalty(z),
            'reg_high': self._penalty(self.abstract(z)),
        }
        total = (m['variational_reconstruction'] + cfg.kl_weight*m['variational_kl']
                 + cfg.prior_nll_weight*m['prior_nll']
                 + cfg.physics_weight*(m['physics_current'] + m['physics_future'])
                 + cfg.tactical_weight*m['tactical_embedding'] + cfg.subgoal_weight*m['tactical_subgoal']
                 + self.weight * (.5 * (m['reg_low'] + m['reg_high'])))
        return total, m


def projected_loss(proj, pdf=False):
    """Matched S5 normalization or attachment's 17-node, unscaled quadrature."""
    t = torch.linspace(-3. if pdf else 0., 3., 17, device=proj.device, dtype=proj.dtype)
    target = torch.exp(-.5*t.square())
    phase = proj.unsqueeze(-1)*t
    dist = (phase.cos().mean(0)-target).square()+phase.sin().mean(0).square()
    if pdf:
        return (dist*target*(6./16.)).sum(-1).mean()
    return (2*len(proj))*torch.trapezoid(dist*target,t,dim=-1).mean()
