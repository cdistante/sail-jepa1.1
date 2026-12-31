import unittest
import torch
from sail_jepa_ph.sail_ph_pairrank import PairReadout,prepare,correction,I,J,CAP
from sail_jepa_ph.sail_ph_psd import frozen_readout,geometry,projected_terms
from sail_jepa_ph.sail_ph_latentcost import means
from sail_jepa_ph.sail_port_hamiltonian import VariationalPortHamiltonianJEPA
from sail_jepa_ph.sail_jepa import PhysicsProbe
from sail_jepa_ph.sail_ph_psd import projected_loss

class Projected(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.xy=torch.cartesian_prod(torch.tensor([-1.,-.3,1.]),torch.tensor([-1.,.51,1.])).double()[None].repeat(4,1,1)
        self.p=torch.rand(4,9,dtype=torch.double)*.015
        self.t=torch.randn_like(self.p)*.45
        self.b=prepare(self.xy,self.p,self.t)

    def test_readout_and_freeze(self):
        h=PairReadout()
        x=torch.randn(4,9,199,requires_grad=True)
        with self.assertRaises(ValueError):frozen_readout(h,x)
        h.eval().requires_grad_(False)
        y=frozen_readout(h,x)
        torch.testing.assert_close(y,h(x),atol=0.,rtol=0.)
        y.square().sum().backward()
        self.assertGreater(x.grad.abs().max().item(),0.)
        self.assertTrue(all(k.grad is None for k in h.parameters()))

    def test_controller_routes_gradients(self):
        flap,limit,weight=geometry(self.b)
        self.assertTrue(torch.equal(flap,self.xy[:,I,0]==self.xy[:,J,0]))
        r=torch.randn_like(self.t,requires_grad=True)
        f=torch.randn_like(self.t,requires_grad=True)
        for mask in (flap,~flap):
            b=self.b._replace(weight=weight*mask)
            loss,w,v,delta,_=projected_terms(.003*r,.003*f,b,self.t,.046,.19)
            gr,gf=torch.autograd.grad(loss,(r,f))
            self.assertTrue(torch.isfinite(gr).all() and torch.isfinite(gf).all())
            self.assertEqual(gr.norm().item()==0.,mask is flap)
            self.assertEqual(gf.norm().item()==0.,mask is not flap)
            self.assertTrue((abs(delta)<=limit+1.e-12).all())

    def test_bound_and_order(self):
        p=self.p.clone()
        p[:,-3:]=1.
        b=prepare(self.xy,p,self.t)
        _,_,weight=geometry(b)
        self.assertTrue((weight[:,(I>=6)|(J>=6)]==0).all())
        raw=.31*self.xy[:,:,0]-.04*self.xy[:,:,1]
        dc=correction(raw,b)
        self.assertLessEqual(dc.abs().max().item(),CAP+1.e-12)
        self.assertAlmostEqual(dc.abs().max().item(),CAP)
        r,f=raw,.005*torch.randn_like(raw)
        ix=torch.randperm(9)
        fun=lambda x,y,b,t:projected_terms(x,y,b,t,.046,.19)[0]
        torch.testing.assert_close(fun(r,f,b,self.t),fun(r[:,ix]+1,f[:,ix]-2,prepare(self.xy[:,ix],p[:,ix],self.t[:,ix]),self.t[:,ix]))
        bad=100*torch.eye(9,dtype=torch.double)[:4]
        self.assertTrue((correction(bad,b)==0.).all())

    def test_gradcheck_and_repeated_roots(self):
        fun=lambda r,f:projected_terms(r,f,self.b,self.t,.046,.19)[0]
        raw=[(.003*torch.randn_like(self.p)).requires_grad_() for _ in range(2)]
        self.assertTrue(torch.autograd.gradcheck(fun,tuple(raw),eps=1.e-7))
        z=torch.zeros_like(self.p,requires_grad=True)
        fun(z,z).backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_drift_gradient(self):
        net=torch.nn.Module()
        net.physics=PhysicsProbe(128).eval().requires_grad_(False)
        core=VariationalPortHamiltonianJEPA().eval().requires_grad_(False)
        core.head_drift.requires_grad_(True)
        x=torch.randn(4,9,199)
        z=x[:,:,:128].reshape(-1,128);u=x[:,:,130:132].reshape(-1,2)
        h=core.trunk(torch.cat((z,u),-1))
        mu=means(core,z,h,core._dense_parameters(z,u)['A'])
        heads=tuple(PairReadout().eval().requires_grad_(False) for _ in range(2))
        d=torch.tensor([[1.,0.]]*4)
        loss=projected_loss(net,heads,x,d,mu,self.b,self.t,.046,.19)
        loss.backward()
        self.assertGreater(core.head_drift.weight.grad.norm().item(),0.)
        self.assertTrue(all(v.grad is None for v in net.parameters()))
if __name__=='__main__':unittest.main()
