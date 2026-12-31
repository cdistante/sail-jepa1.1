"""Sliced variance floor from Ren et al., arXiv:2611.35007, Eq. 1, on SAIL-JEPA."""
import torch
from .sail_sigreg import RegularizedSailJEPA, unit_directions


def svreg(z, directions):
    if z.ndim != 2 or directions.ndim != 2 or len(z) < 2:
        raise ValueError('SVReg needs two or more samples and a matrix of directions')
    projected = z @ directions
    return torch.relu(1. - projected.std(dim=0, correction=1)).square().mean()


class SlicedVarianceSailJEPA(RegularizedSailJEPA):
    def __init__(self, config, kind, weight, sketch_seed):
        if kind != 'svreg':
            raise ValueError(kind)
        super().__init__(config, 'sigreg', weight, sketch_seed)
        self.kind = kind

    def _penalty(self, z):
        if z.device not in self._generators:
            self._generators[z.device] = torch.Generator(device=z.device).manual_seed(self.sketch_seed)
        return svreg(z, unit_directions(z, self._generators[z.device]))
