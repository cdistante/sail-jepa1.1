"""Mean-only runtime interface for a single nine-command comparison."""
import torch
import numpy as np

from .sail_jepa import GaussianPrediction
from .projection import project, quadratic_basis
from .sail_ph_residual import features
from .sail_ph_sequential import select as stage_choices


class MeanOnly:
    def __init__(self,model):
        self.model=model.eval()
        self.config=model.config
    def eval(self): return self
    def encode(self,x): return self.model.encode(x)
    def dynamics(self,z,a): return self.model.dynamics(z,a)
    def physics_distribution(self,prediction):
        m=self.model.physics(prediction.mean)
        return GaussianPrediction(m,torch.zeros_like(m))


class _HeldMean(MeanOnly):
    """Mean-only rollout for nine held commands using the same fitted factors.

    Four physically identical schedule entries collapse to one. The duplicated
    input rows preserve the CPU linear layers' numerical batching path. No
    covariance, log determinant or auxiliary training probe affects the mean.
    """
    def dynamics(self, z, actions):
        if actions.shape != (9, 4, 2) or actions.stride(1) != 0:
            raise ValueError("PH PSD requires nine commands held over four steps")
        core = self.model.low_predictor.core
        c, left, right, drift, _ = core._factors(
            z.repeat_interleave(2, 0), actions[:, 0].repeat_interleave(2, 0))
        A = c * torch.eye(core.d, dtype=z.dtype, device=z.device) + left[::2] @ right[::2]
        mu = z
        out = []
        for _ in range(4):
            m, _, gate, _ = core.head_var(mu).chunk(4, -1)
            mu = (A @ mu.unsqueeze(-1)).squeeze(-1) + (drift[::2] + gate.tanh() * m)
            out.append(mu)
        return torch.stack(out, 1)

    def physics_distribution(self, prediction):
        output = self.model.physics(prediction)
        return GaussianPrediction(output, torch.zeros_like(output))


class Selector:
    """A fixed PH PSD selector. The external controller supplies feasible commands and costs."""

    def __init__(self, model, heads):
        self.model = _HeldMean(model.eval().requires_grad_(False))
        self.heads = tuple(h.eval().requires_grad_(False) for h in heads)



    @torch.inference_mode()
    def _score(self, case):
        u = np.asarray(case["commands"])
        xy = np.asarray(case["coordinates"], dtype=float)
        cost = np.asarray(case["physical_cost"], dtype=float)
        mask = np.asarray(case["valid"], dtype=bool)
        if (u.shape != (9, 2) or xy.shape != (9, 2) or cost.shape != (9,)
                or mask.shape != (9,) or not mask.all() or not np.isfinite(cost).all()
                or not np.isfinite(xy).all() or abs(xy).max() > 1.000001):
            raise ValueError("PH PSD requires a complete chart-safe 3 by 3 comparison")
        x = features(self.model, case["observation"], torch.as_tensor(u)[None],
                     torch.as_tensor(case["direction"])[None])
        raw = [head(x)[0].numpy() for head in self.heads]
        fits = [project(xy, scores) for scores in raw]
        basis = quadratic_basis(xy)
        applied = [(cost + basis @ row[0]) - cost for row in fits]
        first, final = stage_choices(u, cost, *applied)
        nominal = int(np.argmin(cost))
        info = dict(active=any(v[1] for v in fits), first_active=fits[0][1], flap_active=fits[1][1],
                    capped=any(v[3] for v in fits), fiterr=max(v[2] for v in fits),
                    physical_idx=nominal, first_idx=int(first), max_l1=max(float(abs(v[0]).sum()) for v in fits),
                    changed=int(final) != nominal)
        return int(final), info, raw, applied

    def select(self, case):
        return self._score(case)[:2]
