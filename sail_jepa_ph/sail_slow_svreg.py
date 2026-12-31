"""Slow SVReg penalties and gated transitions for SAIL-JEPA, full and Lite.

Ren et al., https://arxiv.org/html/2611.35007v1, Eqs. 1–3 and Appendix C.
The temporal objective differentiates through both adjacent observations.
The sailing models keep S5's EMA prediction targets, encoders, physical probe
and subgoal loss. They do not replicate the paper's visual transformer or CEM.
"""
from dataclasses import replace

import torch
from torch import nn

from .sail_focus_lite import ResidualDynamics
from .sail_jepa import GaussianPrediction, SailJEPAConfig, VariationalDynamics
from .sail_svreg import SlicedVarianceSailJEPA

ARMS = ('slow', 'slow_lite')
GATE_INIT = .1


def slow_penalty(embeddings, valid=None):
    """Eq. 2 on adjacent 5 s frames, never across different batch elements.

    The first time slot is the context. The mask describes subsequent frames.
    The denominator is twice the trace of the population covariance over
    distinct time slots belonging to at least one valid consecutive pair.
    """
    if embeddings.ndim != 3 or embeddings.size(1) < 2 or embeddings.size(-1) < 8:
        raise ValueError('Expected [batch, context + frames, latent_dim >= 8]')
    b = embeddings[..., -(embeddings.size(-1) // 8):]
    if valid is None:
        valid = torch.ones_like(b[:, 1:, 0], dtype=torch.bool)
    if valid.shape != b[:, 1:, 0].shape:
        raise ValueError('Low-level validity mask must describe future frames')
    valid = valid.bool()
    edges = valid & nn.functional.pad(valid[:, :-1], (1, 0), value=True)
    nodes = nn.functional.pad(edges, (0, 1)) | nn.functional.pad(edges, (1, 0))
    if not bool(edges.any()):
        return b[nodes].sum()
    diff = b[:, 1:][edges] - b[:, :-1][edges]
    variance = b[nodes].var(dim=0, correction=0).sum()
    return diff.square().sum(-1).mean() / (2 * variance).clamp_min(1.e-8)


class GatedVariationalDynamics(VariationalDynamics):
    """S5 GRU with gated per-step innovations, rolled out at the prior mean.

    The GRU represents the causal context and action prefix. The next Gaussian
    is conditional on previous prior means. The gate scales the entire learned
    mean increment, including the latent-variable term. Observation noise
    retains S5's bounds. No posterior sample is fed into subsequent steps.
    """

    def __init__(self, original):
        # Preserve every common tensor and the random stream of the v1 run.
        with torch.random.fork_rng(devices=[]):
            super().__init__(original.config)
        self.load_state_dict(original.state_dict(), strict=True)
        self.gate = nn.Parameter(torch.full((self.config.latent_dim,), GATE_INIT))

    def _parameters_for_actions(self, latent, actions):
        hidden, prior, absolute, gain, noise = super()._parameters_for_actions(latent, actions)
        step = self.gate * (absolute - latent[:, None])
        gain = self.gate * gain
        increment = step + gain * prior.mean
        previous = nn.functional.pad(increment[:, :-1].cumsum(dim=1), (0, 0, 1, 0))
        base = latent[:, None] + previous + step
        return hidden, prior, base, gain, noise


class GatedLiteDynamics(ResidualDynamics):
    """Lite's deterministic 64-unit point predictor with the same learned gate."""

    def __init__(self, config):
        super().__init__(config)
        self.gate = nn.Parameter(torch.full((config.latent_dim,), GATE_INIT))

    def forward(self, latent, actions):
        if (latent.ndim != 2 or latent.size(-1) != self.config.latent_dim
                or actions.ndim != 3 or actions.size(0) != len(latent)
                or not 1 <= actions.size(1) <= self.config.low_steps or actions.size(-1) != 2):
            raise ValueError('Expected [B, latent_dim] context and [B, 1..low_steps, 2] actions')
        z = latent
        states = []
        for action in actions.unbind(1):
            z = z + self.gate * self.delta(torch.cat((z, action), dim=-1))
            states.append(z)
        mean = torch.stack(states, dim=1)
        return GaussianPrediction(mean, torch.zeros_like(mean))


class SlowSailJEPA(SlicedVarianceSailJEPA):
    """S5 projected variance floor plus variance-normalized temporal loss."""

    def __init__(self, config, kind, weight, sketch_seed):
        if kind not in ARMS or config.latent_dim < 8:
            raise ValueError('Expected slow or slow_lite with at least eight latent dimensions')
        super().__init__(config, 'svreg', weight, sketch_seed)
        self.kind = kind
        self.slow_weight = 1. / weight
        if kind == 'slow':
            self.low_predictor = GatedVariationalDynamics(self.low_predictor)
        else:
            self.config = replace(self.config, tactical_weight=0., kl_weight=0., prior_nll_weight=0.)
            self.low_predictor = GatedLiteDynamics(self.config)

    def loss(self, batch):
        total, terms = super().loss(batch)
        # Re-encode with the online encoder, not the EMA teacher. Both sides
        # of every temporal edge get gradients. These labels never enter the
        # action-conditioned forward prediction or the runtime interface.
        current = self.encode(batch.context)
        following = self.encode(batch.low_target)
        terms['slow'] = slow_penalty(torch.cat((current[:, None], following), 1), batch.low_valid)
        return total + self.slow_weight * terms['slow'], terms


def build_model(arm, config, weight=.2, sketch_seed=721042):
    """Call after torch.manual_seed so the shared layers match the S5 refit."""
    return SlowSailJEPA(config, arm, weight, sketch_seed)
