"""Experimental conditional, metric-weighted port-Hamiltonian latent dynamics.

The Cayley map contracts *homogeneous* differences with frozen coefficients in
one metric. Dependence on the encoder, actions, innovations or drift prevents
this statement from being a global contraction theorem for the learned model.
Use float32 or float64 for the linear algebra. No old checkpoint is changed.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def _eye(n, x):
    return torch.eye(n, device=x.device, dtype=x.dtype)


def _sym(x):
    return .5 * (x + x.mT)


def _small_root(gram):
    """Positive root of I + Gram. No eigenvector gradients at repeated roots.

    The metric construction places the spectrum in [1,10]. Newton iterations
    start above that interval's square roots and converge in six iterations.
    """
    identity = _eye(gram.shape[-1], gram)
    mat = identity + gram
    root = math.sqrt(10.) * identity.expand_as(mat)
    for _ in range(6):
        root = _sym(.5 * (root + torch.linalg.solve(root, mat)))
    return root


def _reduce(v, reduction):
    if reduction == 'mean':
        return v.mean()
    if reduction == 'none':
        return v
    raise ValueError("Expected reduction='mean' or 'none'")


class PortHamiltonianMetricTransition(nn.Module):
    """Apply a conditional affine map to an initial embedding and a held command.

    forward returns (means, A, Q). rollout avoids constructing 128 × 128
    matrices altogether. The linear solve for the generator is 3r × 3r.
    """
    def __init__(self, latent_dim=128, action_dim=2, rank=16, dt=5.,
                 eps_min=.35, eps_max=1., damping_floor=1.e-3):
        super().__init__()
        if not (1 <= rank <= latent_dim and action_dim >= 1 and
                0 < eps_min <= eps_max and dt > 0 and damping_floor > 0 and
                all(map(math.isfinite, (dt, eps_min, eps_max, damping_floor)))):
            raise ValueError('Invalid dimension, timestep, metric bounds or damping floor')
        self.d, self.r, self.action_dim = latent_dim, rank, action_dim
        self.dt, self.eps_min, self.eps_max, self.damping_floor = dt, eps_min, eps_max, damping_floor
        self.trunk = nn.Sequential(nn.Linear(latent_dim + action_dim, 160), nn.GELU(),
                                   nn.Linear(160, 160), nn.GELU())
        self.head_L = nn.Linear(160, self.d * self.r)
        self.head_eps = nn.Linear(160, 1)
        self.head_U = nn.Linear(160, self.d * self.r)
        self.head_V = nn.Linear(160, self.d * self.r)
        self.head_D = nn.Linear(160, self.d * self.r)
        self.head_drift = nn.Linear(160, self.d)
        nn.init.zeros_(self.head_drift.weight)
        nn.init.zeros_(self.head_drift.bias)

    def metric_factors(self, h):
        l = 1.2 * F.normalize(self.head_L(h).reshape(-1, self.d, self.r), dim=1, eps=1.e-8)
        eps = self.eps_min + (self.eps_max - self.eps_min) * self.head_eps(h).sigmoid()
        # Rescale L once, before forming Q, roots and logdet. A repeated maximum
        # has a subgradient rather than a unique derivative. Allow roundoff at 10.
        upper = torch.linalg.eigvalsh(_sym(l.mT @ l))[..., -1:]
        guard = 1. - 64 * torch.finfo(l.dtype).eps
        factor = (3. * guard * eps / upper.clamp_min(1.e-12).sqrt()).clamp_max(1.)
        return l * factor.unsqueeze(-1), eps

    def _geometry(self, h):
        l, eps = self.metric_factors(h)
        w = l / eps.unsqueeze(-1)
        gram = w.mT @ w
        # Q = c(I + WWᵀ). For S = sqrt(I + WᵀW) use
        # sqrt(I + WWᵀ) = I + W(S+I)^{-1}Wᵀ and its inverse.
        c = self.d / (self.d + w.square().sum((-1, -2)))
        s = _small_root(gram)
        plus = torch.linalg.solve(s + _eye(self.r, h), w.mT)
        minus = torch.linalg.solve(s, plus)
        return w, gram, c, plus, minus

    def _dense(self, geo):
        w, gram, c, plus, minus = geo
        eye = _eye(self.d, w)
        scale = c[:, None, None].sqrt()
        q = c[:, None, None] * (eye + w @ w.mT)
        root = scale * _sym(eye + w @ plus)
        inv = _sym(eye - w @ minus) / scale
        logdet = self.d * c.log() + torch.linalg.slogdet(_eye(self.r, w) + gram).logabsdet
        return q, root, inv, logdet

    def compute_metric_geometry(self, h):
        return self._dense(self._geometry(h))

    def compute_metric_roots(self, h):
        return self.compute_metric_geometry(h)[:3]

    def _factors(self, z, action_norm):
        if z.ndim != 2 or z.size(-1) != self.d or action_norm.shape != (len(z), self.action_dim):
            raise ValueError('Expected [B,d] embeddings and [B,action_dim] normalized commands')
        h = self.trunk(torch.cat((z, action_norm), -1))
        geo = self._geometry(h)
        w, _, _, plus, minus = geo
        u, v, d = (layer(h).reshape(-1, self.d, self.r) / math.sqrt(self.d)
                   for layer in (self.head_U, self.head_V, self.head_D))
        # G = -γI + P Bᵀ. The scalar metric normalization cancels in the similarity.
        p = torch.cat((u, v, d), -1)
        b = torch.cat((v, -u, -d), -1)
        hdt = .5 * self.dt
        alpha = 1. + hdt * self.damping_floor
        small = alpha * _eye(3 * self.r, z) - hdt * (b.mT @ p)
        left = (2 * hdt / alpha) * (p - w @ (minus @ p))
        right = torch.linalg.solve(small, (b + w @ (plus @ b)).mT)
        return 2 / alpha - 1., left, right, self.head_drift(h), geo

    def _dense_parameters(self, z, action_norm):
        c, left, right, drift, geo = self._factors(z, action_norm)
        q, root, _, logdet = self._dense(geo)
        return dict(A=c * _eye(self.d, z) + left @ right, drift=drift, Q=q,
                    Q_sqrt=root, log_det_Q=logdet)

    def build_transition_matrix(self, z, action_norm):
        p = self._dense_parameters(z, action_norm)
        return p['A'], p['drift'], p['Q']

    @staticmethod
    def _steps(horizon):
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError('A positive integer prediction horizon is required')
        return range(horizon)

    def rollout(self, z_t, action_norm, horizon=4):
        c, left, right, drift, _ = self._factors(z_t, action_norm)
        values, mu = [], z_t
        for _ in self._steps(horizon):
            mu = c * mu + (left @ (right @ mu.unsqueeze(-1))).squeeze(-1) + drift
            values.append(mu)
        return torch.stack(values, 1)

    def forward(self, z_t, action_norm, horizon=4):
        a, b, q = self.build_transition_matrix(z_t, action_norm)
        values, mu = [], z_t
        for _ in self._steps(horizon):
            mu = (a @ mu.unsqueeze(-1)).squeeze(-1) + b
            values.append(mu)
        return torch.stack(values, 1), a, q


class VariationalPortHamiltonianJEPA(PortHamiltonianMetricTransition):
    """Conditional Gaussian process with innovation parameters evaluated at the mean.

    The discrete Lyapunov recursion is exact for this scheduled linear Gaussian
    process. A network evaluated on each random sample would define a nonlinear
    stochastic transition with different moments. No latent future target is read.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.head_var = nn.Linear(self.d, 4 * self.d)

    def forward(self, z_t, action_norm, horizon=None):
        sequence = action_norm.ndim == 3
        if sequence:
            if action_norm.shape[0] != len(z_t) or action_norm.shape[2] != self.action_dim:
                raise ValueError('Expected a normalized action sequence of shape [B,H,action_dim]')
            n = action_norm.shape[1]
            if horizon is not None and horizon != n:
                raise ValueError('Inconsistent action sequence length')
            steps = self._steps(n)
            # Each map depends on the initial context and its own action only.
            z = z_t[:, None, :].expand(-1, n, -1).reshape(-1, self.d)
            p = self._dense_parameters(z, action_norm.flatten(0, 1))
            p = {k:v.unflatten(0, (len(z_t), n)) for k, v in p.items()}
        else:
            steps = self._steps(4 if horizon is None else horizon)
            p = self._dense_parameters(z_t, action_norm)
        mu = z_t
        cov = z_t.new_zeros(len(mu), self.d, self.d)
        means, covs, vars_, offsets = [], [], [], []
        for k in steps:
            a = p['A'][:, k] if sequence else p['A']
            b = p['drift'][:, k] if sequence else p['drift']
            m, log_s, g, log_sig = self.head_var(mu).chunk(4, -1)
            g = g.tanh()
            offset = b + g*m
            w = (F.softplus(log_sig) + 1.e-4).square() + (g * (F.softplus(log_s) + 1.e-4)).square()
            mu = (a @ mu.unsqueeze(-1)).squeeze(-1) + offset
            cov = _sym((a @ cov) @ a.mT) + torch.diag_embed(w)
            means.append(mu)
            covs.append(cov)
            vars_.append(w)
            offsets.append(offset)
        sigma = torch.stack(covs, 1)
        p.update(innovation_var=torch.stack(vars_, 1), mean_offset=torch.stack(offsets, 1))
        return torch.stack(means, 1), sigma.diagonal(dim1=-2, dim2=-1).clamp_min(1.e-12).sqrt(), sigma, p

    def rollout(self, z_t, action_norm, horizon=None):
        return self(z_t, action_norm, horizon)[0]

    def metric_nll_loss(self, z_targets, mu_seq, sigma_diag_seq, aux, reduction='mean'):
        """NLL with covariance D Q^{-1} D, excluding the common 0.5 log(2π).

        This shaped likelihood differs from the likelihood of the propagated
        covariance. D contains stabilized marginal scales of that covariance.
        """
        if mu_seq.shape != z_targets.shape or sigma_diag_seq.shape != mu_seq.shape:
            raise ValueError('Target, mean and marginal scale shapes must match')
        std = (sigma_diag_seq.square() + 1.e-6).sqrt()
        r = (z_targets.detach() - mu_seq) / std
        q, logdet = aux['Q'], aux['log_det_Q']
        if q.ndim == 3:
            q, logdet = q[:, None], logdet[:, None]
        quad = (r * (q @ r.unsqueeze(-1)).squeeze(-1)).sum(-1)
        return _reduce((std.log().sum(-1) + .5*(quad - logdet)) / self.d, reduction)

    def full_nll_loss(self, z_targets, mu_seq, Sigma_seq, reduction='mean'):
        """NLL of the full propagated marginal, with the same jitter and constant."""
        if z_targets.shape != mu_seq.shape or Sigma_seq.shape != (*mu_seq.shape, self.d):
            raise ValueError('Invalid target, mean or covariance shape')
        chol = torch.linalg.cholesky(Sigma_seq + 1.e-6 * _eye(self.d, mu_seq))
        r = torch.linalg.solve_triangular(chol, (z_targets.detach() - mu_seq).unsqueeze(-1), upper=False)
        score = chol.diagonal(dim1=-2, dim2=-1).log().sum(-1) + .5*r.square().sum((-2, -1))
        return _reduce(score / self.d, reduction)
