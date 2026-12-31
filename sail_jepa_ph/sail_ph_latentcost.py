"""Supervise 20 s physical cost differences through the conditional PH drift."""
import torch
from torch import nn
from torch.nn import functional as F
from .sail_ph_pairrank import I,J

def centered(mu):
    return mu-mu.mean(1,keepdim=True)

def means(core,z,H,A):
    """Mean of the PH schedule for held commands. The drift participates at all four steps."""
    mu=z
    b=core.head_drift(H)
    out=[]
    for _ in range(4):
        m,_,gate,_=core.head_var(mu).chunk(4,-1)
        mu=(A@mu.unsqueeze(-1)).squeeze(-1)+(b+gate.tanh()*m)
        out.append(mu)
    return torch.stack(out,1).reshape(-1,9,4,128)

def decode(net,x,direction,mu):
    m=net.physics(mu.reshape(-1,4,128)).reshape(-1,9,4,13)
    north,east=direction.to(m)[:,None,None].unbind(-1)
    along=32*(m[...,0]*north+m[...,1]*east)
    cross=32*(m[...,1]*north-m[...,0]*east)
    align=m[...,6]*north+m[...,5]*east
    off=m[...,5]*north-m[...,6]*east
    motion=torch.stack((along,cross,align,off,m[...,3],m[...,4],m[...,7],m[...,8]),-1).flatten(2)
    return torch.cat((x[...,:135],motion,centered(motion)),2)

class ContrastProbe(nn.Module):
    """Development-only scalar. Candidate identity is visible solely through forecast differences."""
    def __init__(self,x,base):
        super().__init__()
        shared=x[:,0,:130]
        self.register_buffer('mean',shared.mean(0))
        self.register_buffer('scale',shared.std(0).clamp_min(.01))
        self.register_buffer('unit',centered(base).square().mean((0,1,3),keepdim=True).sqrt().clamp_min(1.e-6))
        self.context=nn.Sequential(nn.Linear(130,48),nn.SiLU(),nn.Linear(48,32))
        self.project=nn.Linear(512,32,bias=False)

    def forward(self,x,mu):
        c=self.context(((x[:,0,:130]-self.mean)/self.scale).clamp(-5,5))
        v=self.project((centered(mu)/self.unit).flatten(2))
        return (c[:,None,:]*v).sum(2)/(32**.5)

def gap_loss(out,physical,truth,weight,scale):
    """Estimate dimensionless residuals. Supervise total realized differences in training units."""
    residual=(truth-physical).detach()/scale
    error=out.double()-residual
    delta=error[:,I]-error[:,J]
    return (F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none')*weight).sum(1).mean()

def anchor(mu,target,unit):
    # Keep both the absolute forecast and its response to a change in command close to PH.
    change=mu-target
    return (change/.02).square().mean()+.1*(centered(change)/unit).square().mean()
