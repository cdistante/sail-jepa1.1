"""Experimental SAIL-JEPA with a conditional port-Hamiltonian predictor.

The predictor consumes only the online context and the candidate actions.
Training scores its predictive distribution directly against EMA targets.
There is no future-conditioned posterior or KL term. No controller, existing
checkpoint or legacy model class is modified by importing this module.
"""
from dataclasses import fields, replace
from math import isfinite
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .sail_sigreg import projected_loss as projected_statistic
from .sail_jepa import (GaussianPrediction, ObservationBatch, PhysicsProbe, SailJEPA,
                        SailJEPAConfig, _masked_mean)
from .sail_port_hamiltonian import VariationalPortHamiltonianJEPA
from .sail_sigreg import sigreg, unit_directions


class LatentPrediction(NamedTuple):
    mean: Tensor        # [B, H, d]
    std: Tensor         # [B, H, d] marginal standard deviations
    covariance: Tensor  # [B, H, d, d] propagated innovation covariance


class PortHamiltonianDynamics(nn.Module):
    """Keep the original [batch, steps, 2] normalized rudder/flap interface."""
    def __init__(self, config, rank):
        super().__init__()
        self.config = config
        self.core = VariationalPortHamiltonianJEPA(
            latent_dim=config.latent_dim, action_dim=2, rank=rank, dt=config.control_dt_seconds)

    def rollout(self, z, actions):
        if (z.ndim != 2 or z.size(-1) != self.config.latent_dim
                or actions.ndim != 3 or actions.size(0) != len(z) or actions.size(-1) != 2
                or not 1 <= actions.size(1) <= self.config.low_steps):
            raise ValueError('Expected [B, d] context and [B, 1..low_steps, 2] actions')
        mean, std, cov, aux = self.core(z, actions, horizon=actions.size(1))
        return LatentPrediction(mean, std, cov), aux

    def forward(self, latent, actions):
        return self.rollout(latent, actions)[0]


class CovariancePhysicsProbe(PhysicsProbe):
    """Reuse the original 13-output probe, with its exact tanh Jacobian."""
    def __init__(self, probe):
        nn.Module.__init__(self)
        self.hidden = probe.hidden
        self.output = probe.output

    def distribution(self, prediction):
        if not isinstance(prediction, LatentPrediction):
            return super().distribution(prediction)
        hidden = self.hidden(prediction.mean).tanh()
        jacobian = (self.output.weight * (1.-hidden.square()).unsqueeze(-2)) @ self.hidden.weight
        # Diagonal of J Sigma J^T, including cross-component correlations.
        variance = ((jacobian @ prediction.covariance) * jacobian).sum(-1)
        return GaussianPrediction(self.output(hidden), (variance.clamp_min(0.) + 1.e-10).sqrt())


def metric_projections(z, root, directions):
    """Project each online latent along its unit vector Q^(1/2) u / ||Q^(1/2) u||."""
    if (z.ndim != 2 or root.shape != (len(z), z.size(-1), z.size(-1))
            or directions.ndim != 2 or directions.size(0) != z.size(-1)):
        raise ValueError('Expected z [B,d], metric roots [B,d,d] and directions [d,K]')
    warped = F.normalize(root @ directions, dim=1)
    return (z.unsqueeze(1) @ warped).squeeze(1)


def _mask(valid, shape, device):
    if valid is None:
        return torch.ones(shape, device=device, dtype=torch.bool)
    if valid.shape != shape:
        raise ValueError('Training mask shape must match the target batch axes')
    return valid.to(device=device, dtype=torch.bool)


def _pick(obs, valid):
    # Only genuine observations reach the EMA encoder. Padded targets may be NaN.
    return ObservationBatch(**{
        f.name: None if (v := getattr(obs, f.name)) is None else v[valid]
        for f in fields(obs)
    })


class PortHamiltonianSailJEPA(SailJEPA):
    """Isolated model with a choice of two different latent scoring rules.

    'metric' uses precision diag(1/std) Q diag(1/std). 'full' scores the
    propagated covariance directly. Both use the latter for the physical
    uncertainty readout. The metric score is not a likelihood for Sigma.
    """
    def __init__(self, config=None, seed=42, *, rank=16, likelihood='metric',
                 sigreg_weight=.1, slices=256):
        if likelihood not in ('metric', 'full'):
            raise ValueError("likelihood must be 'metric' or 'full'")
        if (not isfinite(sigreg_weight) or sigreg_weight < 0
                or not isinstance(slices, int) or slices < 1):
            raise ValueError('Expected a nonnegative SIGReg weight and positive projection count')
        # Preserve the shared initializations, EMA, tactic and physical readout.
        super().__init__(replace(config or SailJEPAConfig(), variance_weight=0.,
                                 covariance_weight=0., kl_weight=0., prior_nll_weight=1.))
        self.low_predictor = PortHamiltonianDynamics(self.config, rank)
        self.physics_probe = CovariancePhysicsProbe(self.physics_probe)
        self.likelihood = likelihood
        self.sigreg_weight = sigreg_weight
        self.slices = slices
        self.sketch_seed = 721000 + seed
        self._generators = {}

    def _penalties(self, z, root):
        if len(z) < 2 or self.sigreg_weight == 0:
            return z.new_zeros(()), z.new_zeros(())
        if z.device not in self._generators:
            self._generators[z.device] = torch.Generator(device=z.device).manual_seed(self.sketch_seed)
        gen = self._generators[z.device]
        # Only the first command defines the local geometry at the current state.
        if root.ndim == 4:
            root = root[:, 0]
        warped = metric_projections(z, root, unit_directions(z, gen, self.slices))
        high = self.abstract(z)
        return projected_statistic(warped), sigreg(high, unit_directions(high, gen, self.slices))

    def loss(self, batch, *, return_prediction=False):
        """Return the scalar loss, per-task terms and optionally the same prior rollout."""
        cfg = self.config
        z = self.encode(batch.context)
        pred, aux = self.low_predictor.rollout(z, batch.actions)
        valid = _mask(batch.low_valid, pred.mean.shape[:-1], z.device)
        tactical = _mask(batch.tactical_valid, z.shape[:-1], z.device)
        reg_low, reg_high = self._penalties(z, aux['Q_sqrt'])
        zero = z.sum() * 0.
        nll = future = goal = subgoal = zero
        if valid.any():
            with torch.no_grad():
                target = torch.zeros_like(pred.mean)
                target[valid] = self.encode(_pick(batch.low_target, valid), target=True)
            core = self.low_predictor.core
            if self.likelihood == 'metric':
                scores = core.metric_nll_loss(target, pred.mean, pred.std, aux, reduction='none')
            else:
                scores = core.full_nll_loss(target, pred.mean, pred.covariance, reduction='none')
            nll = _masked_mean(scores, valid)
            future = F.smooth_l1_loss(self.physics(pred.mean[valid]), batch.physics_future[valid].detach())
        if tactical.any():
            with torch.no_grad():
                high_target = self.target_upper_encoder(self.encode(
                    _pick(batch.tactical_target, tactical), target=True))
            horizon = torch.as_tensor(batch.tactical_horizon_seconds, device=z.device)
            task = self.tactical(z[tactical], batch.route_context[tactical],
                                 horizon[tactical] if horizon.ndim else horizon)
            goal = F.mse_loss(task.latent, high_target)
            subgoal = F.smooth_l1_loss(task.subgoal, batch.tactical_subgoal[tactical].detach())
        now = F.smooth_l1_loss(self.physics(z), batch.physics_current.detach())
        metrics = dict(prior_nll=nll, physics_current=now, physics_future=future,
                       tactical_embedding=goal, tactical_subgoal=subgoal,
                       reg_low=reg_low, reg_high=reg_high)
        total = (nll + cfg.physics_weight*(now + future) + cfg.tactical_weight*goal
                 + cfg.subgoal_weight*subgoal + self.sigreg_weight*.5*(reg_low + reg_high))
        return (total, metrics, pred) if return_prediction else (total, metrics)
