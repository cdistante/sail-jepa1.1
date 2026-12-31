import unittest
import torch
from sail_jepa_ph.sail_port_hamiltonian import VariationalPortHamiltonianJEPA
from sail_jepa_ph.sail_ph_latentcost import ContrastProbe,means,gap_loss,anchor
from sail_jepa_ph.sail_ph_pairrank import I,J

class LatentCost(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x=torch.randn(4,9,199)
        self.x[:,:,:130]=self.x[:,0:1,:130].clone()
        self.c=VariationalPortHamiltonianJEPA().requires_grad_(False)
        self.c.head_drift.requires_grad_(True)

    def test_schedule_and_gradient(self):
        c=self.c
        z=self.x[:,:,:128].reshape(-1,128).contiguous()
        u=self.x[:,:,130:132].reshape(-1,2).contiguous()
        h=c.trunk(torch.cat((z,u),-1))
        a=c._dense_parameters(z,u)['A']
        orig=c(z,u,4)[0]
        mu=means(c,z,h,a)
        torch.testing.assert_close(mu.reshape_as(orig),orig,rtol=0,atol=0)
        base=mu.detach()
        self.assertEqual(float(anchor(base,base,1)),0.)
        probe=ContrastProbe(self.x,base)
        out=probe(self.x,mu)
        out.square().mean().backward()
        self.assertTrue(c.head_drift.weight.grad.isfinite().all() and c.head_drift.weight.grad.norm()>0)
        self.assertTrue(all(p.grad is None for name,p in c.named_parameters() if 'head_drift' not in name))
        ix=torch.randperm(9)
        torch.testing.assert_close(probe(self.x[:,ix],base[:,ix]),out.detach()[:,ix],atol=2e-4,rtol=1.e-4)

    def test_pair_sign_units_and_shift(self):
        p,y=torch.randn(2,9,dtype=torch.float64),torch.randn(2,9,dtype=torch.float64)
        w=torch.ones(2,len(I))/len(I)
        exact=(y-p)/.03
        self.assertLess(float(gap_loss(exact+20,p,y,w,.03)),1.e-20)
        self.assertGreater(float(gap_loss(-exact,p,y,w,.03)),0.)
        self.assertAlmostEqual(float(gap_loss(0*exact,p,y,w,.03)),float(gap_loss(0*exact,p+7,y-9,w,.03)))
if __name__=='__main__':unittest.main()
