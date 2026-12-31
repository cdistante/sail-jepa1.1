"""Deterministic point-prediction ablation for the S5 sailing experiments.

Only the low-level transition changes relative to the pilot point objective.
The upper subgoal, physics probe and EMA encoders remain those of SailJEPA.
Zero standard deviations are interface placeholders, not calibrated forecasts.
"""
from dataclasses import replace

import torch
from torch import nn

from .sail_jepa import GaussianPrediction, SailJEPA, SailJEPAConfig


class ResidualDynamics(nn.Module):
    """Apply one shared action-conditioned residual map per 5 s control step."""

    def __init__(self, config: SailJEPAConfig):
        super().__init__()
        self.config = config
        dim = config.latent_dim
        self.delta = nn.Sequential(nn.Linear(dim + 2, 64), nn.GELU(), nn.Linear(64, dim))

    def forward(self, latent, actions):
        if (latent.ndim != 2 or latent.size(-1) != self.config.latent_dim
                or actions.ndim != 3 or actions.size(0) != latent.size(0)
                or not 1 <= actions.size(1) <= self.config.low_steps or actions.size(2) != 2):
            raise ValueError('Expected [B, latent_dim] context and [B, 1..low_steps, 2] actions')
        states = []
        z = latent
        for action in actions.unbind(dim=1):
            z = z + self.delta(torch.cat((z, action), dim=-1))
            states.append(z)
        mean = torch.stack(states, dim=1)
        return GaussianPrediction(mean, torch.zeros_like(mean))

    def training_terms(self, latent, actions, target):
        prediction = self(latent, actions)
        if target.shape != prediction.mean.shape:
            raise ValueError('Low-level EMA targets must match the predicted embedding sequence')
        error = (prediction.mean - target.detach()).square().mean(-1)
        return prediction, error, torch.zeros_like(error), torch.zeros_like(error)
