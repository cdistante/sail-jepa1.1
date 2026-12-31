import unittest

import torch

from sail_jepa_ph.sail_ph_pairrank import I,J,PairReadout,prepare,objective,pair_loss,correction,TAU
from sail_jepa_ph.sail_ph_pairweight import cost_weighted,training_scale


class TestPairWeight(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.xy=torch.cartesian_prod(torch.tensor([-1.,.51,1.]),torch.tensor([-1.,-.28,1.])).double()[None].repeat(20,1,1)
        self.p=torch.rand(20,9,dtype=torch.float64)*.015
        self.t=torch.rand_like(self.p)
        self.b=prepare(self.xy,self.p,self.t)
        self.stats=training_scale(self.b,self.t)

    def test_exact_cost_and_original_pool(self):
        b=cost_weighted(self.b,self.t,self.stats)
        for k in ('sign','basis','inverse','physical'):
            self.assertIs(getattr(b,k),getattr(self.b,k))
        for k,(i,j) in enumerate(zip(I,J,strict=True)):
            cat=2 if i//3!=j//3 and i%3!=j%3 else (0 if i%3==j%3 else 1)
            mult=1.+torch.minimum(abs(self.t[:,i]-self.t[:,j])/self.stats['scale'],torch.tensor(4.))
            torch.testing.assert_close(b.weight[:,k],self.b.weight[:,k]*mult/self.stats['means'][cat])
        self.assertGreater(float(b.weight.sum(1).std()),0.)

    def test_no_future_normalization(self):
        stats={'scale':.1,'means':[1.,2.,3.]}
        y=torch.arange(9).repeat(20,1).double()*100
        b=cost_weighted(self.b,y,stats)
        self.assertEqual(stats,{'scale':.1,'means':[1.,2.,3.]})
        torch.testing.assert_close(b.weight[:,0],self.b.weight[:,0]*2.5)
        ties=prepare(self.xy,self.p,self.p*0)
        self.assertTrue((cost_weighted(ties,self.p*0,stats).weight==0).all())
        with self.assertRaises(ValueError):cost_weighted(self.b,self.p*float('nan'),stats)

    def test_rare_single_pair_retained(self):
        p=torch.ones_like(self.p)
        p[:,:2]=0.
        b=prepare(self.xy,p,self.t)
        w=cost_weighted(b,self.t,self.stats)
        self.assertTrue((b.weight[:,0]==1).all())
        self.assertGreater(float(w.weight[:,0].std()),0.)
        self.assertTrue(torch.equal(w.weight>0,b.weight>0))

    def test_matched_objective_and_detachment(self):
        x=torch.randn(20,9,199,requires_grad=True)
        model=PairReadout()
        model.normalize_from_train(x)
        raw=model(x)
        b=cost_weighted(self.b,self.t,self.stats)
        expected=pair_loss(correction(raw,b),b)+.5*(raw/TAU).square().mean()
        loss=objective(raw,b,.5)
        torch.testing.assert_close(expected,loss)
        loss.backward()
        self.assertIsNone(x.grad)
        self.assertTrue(all(v.grad.isfinite().all() for v in model.parameters()))
        self.assertEqual(sum(v.numel() for v in model.parameters()),6945)

    def test_invariant_permutations(self):
        ix=torch.randperm(9)
        b=prepare(self.xy[:,ix],self.p[:,ix],self.t[:,ix])
        w=cost_weighted(b,self.t[:,ix],self.stats)
        raw=torch.randn_like(self.t)*.004
        torch.testing.assert_close(objective(raw[:,ix],w,.5),
                      objective(raw,cost_weighted(self.b,self.t,self.stats),.5))


if __name__=='__main__':unittest.main()
