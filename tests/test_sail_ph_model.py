import unittest
from dataclasses import replace

import torch

from sail_jepa_ph.sail_jepa import (AIS_FEATURES, BATHYMETRY_CHANNELS, PHYSICS_DIM, ROUTE_FEATURES,
                             SUBGOAL_DIM, TELEMETRY_DIM, WEATHER_CHANNELS, ObservationBatch,
                             SailJEPABatch, SailJEPAConfig)
from sail_jepa_ph.sail_ph_model import LatentPrediction, PortHamiltonianSailJEPA, metric_projections
from sail_jepa_ph.sail_sigreg import sigreg
from sail_jepa_ph.sail_sigreg import projected_loss


def _obs(*shape):
    return ObservationBatch(
        torch.randn(*shape, 8, TELEMETRY_DIM),
        torch.randn(*shape, WEATHER_CHANNELS, 7, 7),
        torch.randn(*shape, BATHYMETRY_CHANNELS, 7, 7),
        torch.randn(*shape, 2, AIS_FEATURES),
        torch.ones(*shape, 2, dtype=torch.bool))


def _batch():
    return SailJEPABatch(
        context=_obs(3), actions=torch.rand(3, 4, 2)*2-1, low_target=_obs(3, 4),
        physics_current=torch.randn(3, PHYSICS_DIM), physics_future=torch.randn(3, 4, PHYSICS_DIM),
        route_context=torch.randn(3, ROUTE_FEATURES),
        tactical_horizon_seconds=torch.tensor([600., 900., 3600.]),
        tactical_target=_obs(3), tactical_subgoal=torch.randn(3, SUBGOAL_DIM),
        low_valid=torch.tensor([[True, True, False, False], [True]*4, [False, True, True, False]]),
        tactical_valid=torch.tensor([True, False, True]))


class PortHamiltonianModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.cfg = SailJEPAConfig(latent_dim=12, low_horizon_seconds=20)

    def model(self, **kw):
        return PortHamiltonianSailJEPA(self.cfg, 42, rank=3, slices=16, **kw)

    def test_forecast_uses_only_the_command_prefix(self):
        m = self.model().eval()
        b = _batch()
        z = m.encode(b.context)
        commands = b.actions.requires_grad_()
        p = m.dynamics(z, commands)
        altered = commands.detach().clone()
        altered[:, 2:] *= -1
        q = m.dynamics(z, altered)
        for a1, a2 in zip(p, q):
            torch.testing.assert_close(a1[:, :2], a2[:, :2], rtol=0, atol=0)
        self.assertEqual(p.covariance.shape, (3, 4, 12, 12))
        y = m.physics_distribution(p)
        self.assertEqual(y.mean.shape, (3, 4, PHYSICS_DIM))
        torch.testing.assert_close(y.mean, m.physics(p.mean))
        self.assertTrue((y.std > 0.).all())
        (y.mean[:, 1].square() + y.std[:, 1]).sum().backward()
        self.assertGreater(commands.grad[:, :2].abs().sum().item(), 0.)
        self.assertTrue((commands.grad[:, 2:] == 0.).all())
        with self.assertRaises(ValueError):
            m.dynamics(z, torch.zeros(3, 5, 2))

    def test_actual_probe_keeps_off_diagonal_covariances(self):
        m = self.model().double().eval()
        z = torch.randn(12, dtype=torch.double)
        w = torch.randn(12, 4, dtype=z.dtype)
        cov = (w @ w.T + .01*torch.eye(12, dtype=z.dtype)).requires_grad_()
        p = LatentPrediction(z, cov.diagonal().sqrt(), cov)
        jac = torch.autograd.functional.jacobian(m.physics, z)
        expected = (jac @ cov @ jac.T).diagonal()
        with torch.inference_mode():
            y = m.physics_distribution(p)
            torch.testing.assert_close(y.mean, m.physics(z))
            torch.testing.assert_close(y.std.square(), expected + 1.e-10, rtol=1.e-11, atol=1.e-12)
            self.assertFalse(torch.allclose(y.std.square(), jac.square() @ cov.diagonal()))
        m.physics_distribution(p).std.sum().backward()
        self.assertTrue(torch.isfinite(cov.grad).all())
        self.assertGreater(cov.grad.triu(1).abs().sum().item(), 0.)

    def test_metric_projection_is_normalized_per_sample(self):
        z = torch.randn(9, 12, dtype=torch.double, requires_grad=True)
        u = torch.nn.functional.normalize(torch.randn(12, 17, dtype=z.dtype), dim=0)
        eye = torch.eye(12, dtype=z.dtype).expand(9, -1, -1)
        torch.testing.assert_close(projected_loss(metric_projections(z, eye, u)), sigreg(z, u))
        root = torch.diag_embed(.1 + torch.rand(9, 12, dtype=z.dtype)).requires_grad_()
        actual = metric_projections(z, root, u)
        expected = torch.stack([(a @ q @ u) / (q @ u).norm(dim=0) for a, q in zip(z, root)])
        torch.testing.assert_close(actual, expected)
        projected_loss(actual).backward()
        for v in (z, root):
            self.assertTrue(torch.isfinite(v.grad).all())
            self.assertGreater(v.grad.abs().sum().item(), 0.)

    def test_masked_loss_ema_and_gradients(self):
        for likelihood in ('metric', 'full'):
            with self.subTest(likelihood=likelihood):
                b = _batch()
                m = self.model(likelihood=likelihood).train()
                b.low_target.telemetry[~b.low_valid] = float('nan')
                b.physics_future[~b.low_valid] = float('nan')
                b.tactical_target.ais[~b.tactical_valid] = float('nan')
                b.tactical_subgoal[~b.tactical_valid] = float('nan')
                b.tactical_horizon_seconds[~b.tactical_valid] = float('nan')
                b.low_target.telemetry.requires_grad_()
                b.tactical_target.telemetry.requires_grad_()
                total, terms, pred = m.loss(b, return_prediction=True)
                self.assertTrue(torch.isfinite(total))
                with torch.no_grad():
                    target = m.encode(b.low_target, target=True)
                    replay, aux = m.low_predictor.rollout(m.encode(b.context), b.actions)
                    torch.testing.assert_close(pred.mean, replay.mean)
                    core = m.low_predictor.core
                    target = target.masked_fill(~b.low_valid[..., None], 0.)
                    if likelihood == 'metric':
                        scores = core.metric_nll_loss(target, pred.mean, pred.std, aux, reduction='none')
                    else:
                        scores = core.full_nll_loss(target, pred.mean, pred.covariance, reduction='none')
                    torch.testing.assert_close(terms['prior_nll'], scores[b.low_valid].mean())
                total.backward()
                self.assertIsNone(b.low_target.telemetry.grad)
                self.assertIsNone(b.tactical_target.telemetry.grad)
                for teacher in (m.target_encoder, m.target_upper_encoder):
                    self.assertFalse(teacher.training)
                    self.assertTrue(all(not p.requires_grad and p.grad is None for p in teacher.parameters()))
                for module in (m.encoder, m.upper_encoder, m.low_predictor, m.physics_probe,
                               m.tactical_predictor, m.subgoal_decoder):
                    grads = [p.grad for p in module.parameters() if p.grad is not None]
                    self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                    self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.)
                online, teacher = next(m.encoder.parameters()), next(m.target_encoder.parameters())
                initial = teacher.clone()
                with torch.no_grad():
                    online.add_(.5)
                m.update_target_encoder()
                torch.testing.assert_close(teacher, initial.lerp(online, 1.-m.config.ema_decay))

    def test_missing_targets_do_not_change_predictions_or_contribute_to_loss(self):
        model = self.model()
        batch = _batch()
        _, _, original = model.loss(batch, return_prediction=True)
        masked = replace(batch, low_valid=torch.zeros_like(batch.low_valid),
                         tactical_valid=torch.zeros_like(batch.tactical_valid))
        masked.low_target.telemetry.fill_(float('nan'))
        masked.tactical_target.telemetry.fill_(float('nan'))
        total, metrics, current = model.loss(masked, return_prediction=True)
        for a, b in zip(original, current):
            torch.testing.assert_close(a, b, atol=0., rtol=0.)
        for key in ('prior_nll', 'physics_future', 'tactical_embedding', 'tactical_subgoal'):
            self.assertEqual(metrics[key].item(), 0.)
        self.assertTrue(torch.isfinite(total))
        with self.assertRaises(ValueError):
            model.loss(replace(masked, low_valid=torch.ones(3, 1, dtype=torch.bool)))


if __name__ == '__main__':
    unittest.main()
