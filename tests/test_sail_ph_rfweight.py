import unittest

import torch

from sail_jepa_ph.sail_ph_pairrank import I,J,PairReadout,prepare,objective
from sail_jepa_ph.sail_ph_pairweight import cost_weighted,training_scale
from sail_jepa_ph.sail_ph_rfweight import actuator_weights


class TestRFWeight(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(649)
        self.xy=torch.cartesian_prod(torch.tensor([-1.,-.51,1.]),torch.tensor([-1.,.34,1.])).double()[None].repeat(22,1,1)
        self.p=torch.rand(22,9,dtype=torch.float64)*.015
        self.t=torch.rand_like(self.p)
        self.b=prepare(self.xy,self.p,self.t)
        self.stats=training_scale(self.b,self.t)

    def test_only_intended_weights_change(self):
        base=self.b
        full=cost_weighted(base,self.t,self.stats)
        primary=actuator_weights(base,self.t,self.stats)
        diag=actuator_weights(base,self.t,self.stats,'rudder_only')
        for k,(i,j) in enumerate(zip(I,J,strict=True)):
            r,f=bool(i//3!=j//3),bool(i%3!=j%3)
            self.assertTrue(torch.equal(primary.weight[:,k],(full if r else base).weight[:,k]))
            self.assertTrue(torch.equal(diag.weight[:,k],(full if r and not f else base).weight[:,k]))
        for w in (primary,diag):
            self.assertTrue(torch.equal(w.weight>0,base.weight>0))
            for k in ('basis','sign','inverse','physical'): self.assertIs(getattr(w,k),getattr(base,k))

    def test_single_pair_unchanged_flap(self):
        p=torch.ones_like(self.t)
        p[:,:2]=0
        b=prepare(self.xy,p,self.t)
        self.assertTrue((b.weight[:,0]==1).all())
        self.assertTrue(torch.equal(b.weight,actuator_weights(b,self.t,self.stats).weight))
        p[:,1]=1;p[:,3]=0
        b=prepare(self.xy,p,self.t)
        self.assertGreater(float(actuator_weights(b,self.t,self.stats).weight.sum(1).std()),0.)

    def test_permutation_and_units(self):
        from sail_jepa_ph.sail_ph_pairrank import normalized
        ix=torch.randperm(9)
        q=normalized(self.xy[:,ix]*.03+.02)
        b=prepare(q,self.p[:,ix],self.t[:,ix])
        y=torch.randn_like(self.p)*.01
        for mode in ('differential','rudder_only'):
            a=actuator_weights(self.b,self.t,self.stats,mode)
            w=actuator_weights(b,self.t[:,ix],self.stats,mode)
            torch.testing.assert_close(objective(y,a,.5),objective(y[:,ix],w,.5))

    def test_invalid_and_tied(self):
        b=prepare(self.xy,self.p,torch.zeros_like(self.t))
        self.assertTrue((actuator_weights(b,self.t,self.stats).weight==0.).all())
        with self.assertRaises(ValueError): actuator_weights(b,self.t,self.stats,'other')

    def test_detachment(self):
        b=actuator_weights(self.b,self.t.requires_grad_(),self.stats)
        x=torch.randn(22,9,199,requires_grad=True)
        model=PairReadout();model.normalize_from_train(x)
        objective(model(x),b,.5).backward()
        self.assertIsNone(self.t.grad)
        self.assertIsNone(x.grad)
        self.assertTrue(all(v.grad.isfinite().all() for v in model.parameters()))


if __name__=='__main__':unittest.main()
