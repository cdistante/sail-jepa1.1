"""Differentiate through frozen PH decision heads and the deployed constrained fit."""
import torch
import torch.nn.functional as F
from .sail_ph_pairrank import I,J,correction,CAP
from .sail_ph_latentcost import decode
from .sail_ph_asym import downside

def frozen_readout(head,features):
    """Match PairReadout, keeping gradients on the forecast, never on the readout."""
    if head.training or any(p.requires_grad for p in head.parameters()):
        raise ValueError('The deployed scoring heads must be frozen')
    score=head.net(((features-head.mean)*head.inv).clamp(-5,5)).squeeze(-1).double()
    return score-score.mean(1,keepdim=True)

@torch.no_grad()
def geometry(batch):
    """Necessary, not sufficient, bounds for each stage to choose a candidate."""
    phi,p=batch.basis,batch.physical
    bound=CAP*(phi[:,:,None]-phi[:,None,:]).abs().amax(-1)
    can_beat=p[:,:,None]-p[:,None,:]<=bound+1.e-10
    same=phi[:,:,None,1]==phi[:,None,:,1]
    viable=can_beat.all(2)
    possible_row=(same & viable[:,None,:]).any(2)
    possible_flap=possible_row & (can_beat|~same).all(2)
    flap=same[:,I,J]
    both=torch.where(flap,possible_flap[:,I]&possible_flap[:,J],viable[:,I]&viable[:,J])
    w=batch.weight*both
    w=w/w.sum(1,keepdim=True).clamp_min(1.e-15)
    return flap,bound[:,I,J],w

def projected_terms(wraw,fraw,batch,truth,s,q):
    """Route differential supervision to the appropriate constrained score."""
    flap,limit,weight=geometry(batch)
    w=correction(wraw,batch)
    f=correction(fraw,batch)
    delta=torch.where(flap,f[:,I]-f[:,J],w[:,I]-w[:,J])
    base=batch.physical[:,I]-batch.physical[:,J]
    actual=truth.detach()[:,I]-truth.detach()[:,J]
    target=(actual-base).clamp(-limit,limit)
    penalty=F.smooth_l1_loss(delta/s,target/s,reduction='none')+downside(base+delta,actual,s,q)
    return (weight*penalty).sum(1).mean(),w,f,delta,weight

def projected_loss(net,heads,x,direction,mu,batch,truth,s,q):
    """Additional term in training only. No differentiable approximation to argmin."""
    feature=decode(net,x,direction,mu)
    rw,rf=(frozen_readout(h,feature) for h in heads)
    return projected_terms(rw,rf,batch,truth,s,q)[0]
