"""Dense oracles for the frozen weighted Cayley map and its learned input dependence."""
import unittest

import torch

from sail_jepa_ph.sail_port_hamiltonian import PortHamiltonianMetricTransition as Transition


def dense_oracle(model, z, a):
    """Use full-size spectral roots and the original implicit midpoint equation."""
    h = model.trunk(torch.cat((z, a), dim=-1))
    L, eps = model.metric_factors(h)
    identity = torch.eye(model.d, dtype=z.dtype, device=z.device)
    q0 = eps.reshape(-1, 1, 1).square() * identity + L @ L.mT
    q = model.d * q0 / q0.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
    lam, basis = torch.linalg.eigh(q)
    root = (basis * lam.sqrt()[:, None]) @ basis.mT
    inv = (basis * lam.rsqrt()[:, None]) @ basis.mT
    u, v, d = (layer(h).reshape(len(z), model.d, model.r) / model.d**.5
               for layer in (model.head_U, model.head_V, model.head_D))
    r = model.damping_floor * identity + d @ d.mT
    g = u @ v.mT - v @ u.mT - r
    cayley = torch.linalg.solve(identity - model.dt * g / 2, identity + model.dt * g / 2)
    return inv @ cayley @ root, model.head_drift(h), q, root, inv, cayley, r


class WeightedCayley(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old)

    def setUp(self):
        old = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, old)
        torch.random.default_generator.manual_seed(42)

    @torch.no_grad()
    def test_full_size_dense_reference_and_frozen_energy(self):
        for seed in (42, 43, 44):
            with self.subTest(seed=seed):
                torch.random.default_generator.manual_seed(seed)
                m = Transition().double()
                z = torch.randn(2, 128, dtype=torch.double)
                a = torch.tensor([[-1., .3], [.2, 1.]], dtype=z.dtype)
                A, b, Q, root, inv, T, R = dense_oracle(m, z, a)
                op, drift, metric = m.build_transition_matrix(z, a)
                h = m.trunk(torch.cat([z, a], -1))
                for got, ref in zip(m.compute_metric_roots(h), (Q, root, inv)):
                    torch.testing.assert_close(got, ref, rtol=2e-9, atol=2e-10)
                for got, ref in zip((op, drift, metric), (A, b, Q)):
                    torch.testing.assert_close(got, ref, rtol=2e-9, atol=2e-10)
                self.assertTrue(torch.equal(drift, torch.zeros_like(drift)))
                eig = torch.linalg.eigvals(op)
                self.assertTrue((eig.abs().amax(-1) < 1.).all())
                self.assertTrue((eig.imag.abs().amax(-1) > 1e-6).all())
                self.assertTrue((torch.linalg.cond(metric) <= 10. + 1e-10).all())
                self.assertTrue((torch.linalg.eigvalsh(metric) > 0).all())
                trace = metric.diagonal(dim1=-2, dim2=-1).sum(-1)
                torch.testing.assert_close(trace, torch.full_like(trace, 128.))
                # Singular norm in energy coordinates, not Euclidean norm of op.
                self.assertTrue((torch.linalg.svdvals(root @ op @ inv)[:, 0] < 1.).all())
                mid = (torch.eye(m.d, dtype=z.dtype) + T) @ root / 2
                diff = metric - op.mT @ metric @ op
                torch.testing.assert_close(diff, 2 * m.dt * mid.mT @ R @ mid,
                                           atol=2e-10, rtol=2e-9)
                self.assertTrue((torch.linalg.eigvalsh(diff) > 0).all())

    @torch.no_grad()
    def test_affine_rollout_freezes_coefficients_and_keeps_batches_separate(self):
        m = Transition(latent_dim=15, rank=3, dt=1.25, damping_floor=.015).double()
        m.head_drift.weight.normal_(0., .05)
        m.head_drift.bias.uniform_(-.2, .2)
        z = torch.randn(3, m.d, dtype=torch.double)
        a = torch.rand(3, 2, dtype=z.dtype) * 2 - 1
        A, b, Q, *_ = dense_oracle(m, z, a)
        mu, history = z, []
        for _ in range(6):
            mu = (A @ mu.unsqueeze(-1)).squeeze(-1) + b
            history.append(mu)
        expected = torch.stack(history, dim=1)
        forecast, op, metric = m(z, a, horizon=6)
        for actual, ref in ((forecast, expected), (op, A), (metric, Q),
                            (m.rollout(z, a), expected[:, :4]),
                            (m.rollout(z, a, horizon=1), expected[:, :1])):
            torch.testing.assert_close(actual, ref, rtol=2e-9, atol=2e-10)
        singleton = torch.cat([m.rollout(v[None], u[None]) for v, u in zip(z, a)])
        torch.testing.assert_close(singleton, expected[:, :4], rtol=2e-9, atol=2e-10)

    def test_collinear_columns_cannot_bypass_condition_limit(self):
        # The uncorrected 1.2 column norm and epsilon=.35 would give kappa > 180.
        m = Transition().double()
        with torch.no_grad():
            m.head_L.weight.zero_()
            m.head_L.bias.view(m.d, m.r).copy_(torch.linspace(.25, 1., m.d)[:, None])
            m.head_eps.weight.zero_()
            m.head_eps.bias.fill_(-32.)
        z = torch.randn(2, m.d, dtype=torch.double, requires_grad=True)
        a = torch.zeros(2, 2, dtype=z.dtype, requires_grad=True)
        q, root, inv = m.compute_metric_roots(m.trunk(torch.cat((z, a), -1)))
        lam = torch.linalg.eigvalsh(q.detach())
        self.assertTrue((lam[:, 0] > 0).all())
        cond = lam[:, -1] / lam[:, 0]
        self.assertTrue(((cond > 1.01) & (cond <= 10. + 1e-10)).all())
        torch.testing.assert_close(root @ root, q, atol=2e-10, rtol=2e-9)
        torch.testing.assert_close(inv @ root, torch.eye(m.d, dtype=z.dtype).expand_as(q),
                                   atol=2e-10, rtol=2e-9)
        weights = torch.randn_like(q)
        loss = ((root + .3 * inv) * weights).sum() + m.rollout(z, a).square().mean()
        loss.backward()
        for v in (m.head_L.bias, m.head_L.weight, z, a):
            self.assertTrue(torch.isfinite(v.grad).all())
        self.assertGreater(m.head_L.bias.grad.abs().max().item(), 1e-10)

    def test_tied_gram_spectrum_has_finite_derivatives(self):
        m = Transition(latent_dim=16, rank=4).double()
        with torch.no_grad():
            m.head_L.weight.zero_()
            m.head_L.bias.copy_(torch.eye(m.d, m.r).flatten())
            m.head_eps.weight.zero_()
            m.head_eps.bias.fill_(1.)
        z = torch.randn(1, m.d, dtype=torch.double)
        a = torch.tensor([[.23, -.46]], dtype=z.dtype)
        v = torch.randn_like(z)
        (m.rollout(z, a)[:, -1] * v).sum().backward()
        self.assertTrue(torch.isfinite(m.head_L.bias.grad).all())
        self.assertGreater(m.head_L.bias.grad.norm().item(), 1e-10)

    @torch.no_grad()
    def test_isotropic_damping_needs_no_oscillatory_pair(self):
        m = Transition(latent_dim=16, rank=3, dt=5., damping_floor=.07).double()
        for head in (m.head_U, m.head_V, m.head_D):
            head.weight.zero_()
            head.bias.zero_()
        z = torch.randn(2, m.d, dtype=torch.double)
        a = torch.zeros(2, 2, dtype=z.dtype)
        y, op, _ = m(z, a)
        s = m.dt * m.damping_floor / 2
        gain = (1 - s) / (1 + s)
        reference = gain * torch.eye(m.d, dtype=z.dtype).expand_as(op)
        torch.testing.assert_close(op, reference, rtol=2e-9, atol=2e-10)
        torch.testing.assert_close(y, torch.stack([z * gain**i for i in range(1, 5)], 1),
                                   rtol=2e-9, atol=2e-10)
        self.assertLess(float(torch.linalg.eigvals(op).imag.abs().max()), 1e-10)

    def test_gradients_and_finite_difference_for_state_and_both_actions(self):
        # Keep the cap inactive here so epsilon can affect the normalized metric.
        m = Transition(latent_dim=12, rank=3, eps_min=.8, eps_max=1.).double()
        z = torch.randn(1, m.d, dtype=torch.double, requires_grad=True)
        a = torch.tensor([[.2, -.3]], dtype=z.dtype, requires_grad=True)
        v = torch.randn(1, 4, m.d, dtype=z.dtype)
        objective = lambda x, u: (m.rollout(x, u) * v).sum()
        self.assertTrue(torch.autograd.gradcheck(objective, (z, a), eps=1e-6,
                                                 atol=2e-6, rtol=2e-4))
        objective(z, a).backward()
        self.assertTrue((a.grad.abs() > 1e-9).all())
        for name, parameter in m.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for head in (m.head_U, m.head_V, m.head_D, m.head_drift, m.head_eps, m.head_L):
            self.assertGreater(head.weight.grad.norm().item(), 1e-10)
        with torch.no_grad():
            controls = torch.tensor([[0., 0.], [.1, 0.], [0., .1]], dtype=z.dtype)
            alternatives = m.rollout(z.expand(3, -1), controls)[:, -1]
            self.assertTrue(((alternatives[1:] - alternatives[:1]).norm(dim=-1) > 1e-8).all())

    @torch.no_grad()
    def test_float32_matches_double_at_deployment_size(self):
        m = Transition()
        z = torch.randn(3, m.d)
        a = torch.rand(3, 2) * 2 - 1
        actual = m.rollout(z, a)
        ref = m.double()(z.double(), a.double())[0]
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual.double(), ref, atol=3e-5, rtol=3e-5)


if __name__ == '__main__':
    unittest.main()
