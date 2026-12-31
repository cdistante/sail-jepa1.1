import unittest

import numpy as np
import torch

from sail_jepa_ph.sail_ph_pairrank import (normalized, prepare, correction, pair_loss, objective,
                                    PairReadout, I, J, TAU, CAP)
from sail_jepa_ph.projection import fit_local_objective, quadratic_basis


class TestPairRank(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(12)
        self.p = .06*torch.rand(30, 9, generator=g, dtype=torch.float64)
        self.t = torch.rand(30, 9, generator=g, dtype=torch.float64)
        self.raw = torch.randn(30, 9, generator=g, dtype=torch.float64)*torch.linspace(.0001,.09,30)[:,None]
        self.xy = torch.cartesian_prod(torch.tensor([-1.,-.51,1.]), torch.tensor([-1.,.34,1.])).double()[None].repeat(30,1,1)
        self.pack = prepare(self.xy,self.p,self.t)

    def test_inference_equivalence(self):
        out = correction(self.raw,self.pack).numpy()
        for i, (q, v) in enumerate(zip(self.xy.numpy(), self.raw.numpy())):
            beta, err = fit_local_objective(v,CAP,coordinates=q)
            if err > .02 or np.abs(beta).max() < 1.e-7:
                beta *= 0.
            np.testing.assert_allclose(out[i],quadratic_basis(q)@beta,atol=2.e-12)
        self.assertTrue(np.all(abs(out) <= CAP+1.e-12))
        self.assertTrue(np.any(np.max(abs(out),1)==0))
        self.assertTrue(np.any(np.max(abs(out),1)>0))

    def test_permutation_and_units(self):
        ix = torch.tensor([4,3,7,1,5,6,0,2,8])
        xy = normalized(self.xy*torch.tensor([4.,6.])+torch.tensor([.01,2.]))
        torch.testing.assert_close(xy,self.xy)
        pack = prepare(xy[:,ix],self.p[:,ix],self.t[:,ix])
        torch.testing.assert_close(objective(self.raw,self.pack,.1),objective(self.raw[:,ix],pack,.1))

    def test_sign_and_ties(self):
        p = self.p*0
        b = prepare(self.xy,p,self.t)
        self.assertLess(pair_loss(self.t,b),pair_loss(-self.t,b))
        self.assertEqual(prepare(self.xy,p,p).weight.sum(),0)
        self.assertAlmostEqual(float(b.weight.sum()),30.)

    def test_bounds_and_labels(self):
        p = torch.ones_like(self.p)
        p[:,0] = 0.
        p[:,1] = .05
        p[:,2] = .23
        b = prepare(self.xy,p,self.t)
        m = b.weight > 0
        self.assertTrue(m[:,(I==0)&(J==1)].all())
        self.assertFalse(m[:,(I==1)&(J==2)].any())
        self.assertEqual(m.sum(),60)
        torch.testing.assert_close(b.weight,prepare(self.xy,p,-self.t).weight)

    def test_l2_and_freeze(self):
        head = PairReadout()
        x = torch.randn(30,9,199,requires_grad=True)
        head.normalize_from_train(x)
        raw = head(x)
        torch.testing.assert_close(raw.sum(1),torch.zeros(30,dtype=torch.float64))
        l = objective(raw,self.pack,.5)
        torch.testing.assert_close(l-objective(raw,self.pack,0.),.5*(raw/TAU).square().mean())
        l.backward()
        self.assertIsNone(x.grad)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters()))

    def test_gradients(self):
        for raw in (torch.zeros_like(self.raw), self.raw*.1):
            val = raw.detach().requires_grad_()
            objective(val,self.pack,.1).backward()
            self.assertTrue(torch.isfinite(val.grad).all())
        self.assertTrue(torch.autograd.gradcheck(lambda z:objective(z,self.pack.rows(slice(2)),.1),
                                                (self.raw[:2].detach().requires_grad_(),),eps=1.e-8))
