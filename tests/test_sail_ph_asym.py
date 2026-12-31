import unittest
import torch
from sail_jepa_ph.sail_ph_asym import asymmetric_loss,downside,regret_scale
from sail_jepa_ph.sail_ph_latentcost import gap_loss
from sail_jepa_ph.sail_ph_pairrank import I,J

class AsymmetricLoss(unittest.TestCase):
    def test_permutation_and_common_shifts(self):
        gen=torch.Generator().manual_seed(543)
        a,b,c=[torch.randn((3,9),dtype=torch.double,generator=gen) for _ in range(3)]
        w=torch.ones((3,36),dtype=torch.double)/36
        q=regret_scale(c,w)
        f=lambda x,y,z:asymmetric_loss(x,y,z,w,.046,q)
        i=torch.randperm(9,generator=gen)
        torch.testing.assert_close(f(a,b,c),f(a[:,i]+11,b[:,i]-7,c[:,i]+3))
        torch.testing.assert_close(f((c-b)/.046,b,c),torch.tensor(0.,dtype=torch.double))
    def test_inversion_and_bounded_gradient(self):
        v=torch.tensor([.08,.08,-.08,-.08,-.08,0.],dtype=torch.double,requires_grad=True)
        y=torch.tensor([.4,-.4,.2,.4,100.,0.],dtype=torch.double)
        h=downside(v,y,.05,.1)
        self.assertEqual(float(h[0].detach()),0.)
        self.assertEqual(float(h[-1].detach()),0.)
        self.assertGreater(h[1],0)
        self.assertGreater(h[3],h[2])
        self.assertEqual(h[3],h[4])
        torch.testing.assert_close(h,downside(-v,-y,.05,.1))
        h.sum().backward()
        self.assertTrue(torch.isfinite(v.grad).all())
        self.assertLessEqual(v.grad.abs().max(),4/.05)
        self.assertLess(v.grad[3],0)
        self.assertGreater(v.grad[1],0)
    def test_floor_and_margin(self):
        a=torch.tensor([.012,.024,.01,.009],dtype=torch.double)
        y=torch.tensor([.08,.08,.01,.01],dtype=torch.double)
        h=downside(a,y,.05,.1)
        self.assertEqual((h>0).tolist(),[True,False,False,True])
        self.assertTrue((downside(y,y,.05,.1)==0).all())
        with self.assertRaises(ValueError):downside(a,y,.05,0.)
    def test_train_quantile_and_mask(self):
        t=torch.arange(9,dtype=torch.double)[None]
        w=torch.zeros(1,36,dtype=torch.double);w[:,:4]=.25
        self.assertEqual(regret_scale(t,w),3.25)
        b=torch.zeros_like(t)
        x=-t.clone().requires_grad_()
        f=lambda y:asymmetric_loss(x,b,y,w,.05,3.25)
        y=t.clone();y[:,-1]=1.e3
        torch.testing.assert_close(f(t),f(y))
        self.assertGreater(f(t),gap_loss(x,b,t,w,.05))
        with self.assertRaises(ValueError):regret_scale(t,w*0)
if __name__=='__main__':unittest.main()
