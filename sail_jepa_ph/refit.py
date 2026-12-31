"""Fit the published heads and the final drift update from development features.

The encoder, PH generator, innovation module and physical probe stay fixed.
Evaluation data and reference decisions never enter these two fitting functions.
"""
import copy

import torch

from .sail_ph_asym import asymmetric_loss, regret_scale
from .sail_ph_latentcost import ContrastProbe, means, anchor
from .sail_ph_pairrank import I, J, normalized, prepare, PairReadout, objective
from .sail_ph_pairweight import cost_weighted, training_scale
from .sail_ph_rfweight import actuator_weights
from .sail_ph_psd import projected_loss


def fit_heads(seed, x, commands, physical, truth):
    """Fit the independent joint and flap readouts on the original common batch schedule."""
    batch = prepare(normalized(commands.double()), physical.double(), truth.double())
    stats = training_scale(batch, truth)
    heads = []
    for weight in (cost_weighted, actuator_weights):
        b = weight(batch, truth, stats)
        idx = torch.where(b.weight.sum(1) > 0)[0]
        if len(idx) == 0:
            raise ValueError("No informative training pairs")
        ids = idx[torch.randint(len(idx), (600, 32), generator=torch.Generator().manual_seed(seed+1))]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            head = PairReadout()
        head.normalize_from_train(x)
        opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.001)
        for ix in ids:
            opt.zero_grad(set_to_none=True)
            loss = objective(head(x[ix]), b.rows(ix), .5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        heads.append(head.eval().requires_grad_(False))
    return heads


@torch.no_grad()
def replay(core,x):
    hs=[];maps=[];forecast=[]
    for xx in x.split(8):
        z=xx[:,:,:128].reshape(-1,128).contiguous()
        u=xx[:,:,130:132].reshape(-1,2).contiguous()
        h=core.trunk(torch.cat([z,u],1))
        a=core._dense_parameters(z,u)['A']
        forecast.append(means(core,z,h,a))
        hs.append(h.reshape(-1,9,160))
        maps.append(a.reshape(-1,9,128,128))
    return torch.cat(hs),torch.cat(maps),torch.cat(forecast)


def fit_drift(net, heads, seed, x, u, p, y, direction):
    """Fit 50 steps in place, returning the two training-only probes for validation."""
    core = net.low_predictor.core
    net.eval().requires_grad_(False)
    u, p, y = u.double(), p.double(), y.double()
    cfg=prepare(normalized(u),p,y)
    w=cfg.weight
    keep=(w>0).any(1)
    scale=float(((y-p)[:,I]-(y-p)[:,J]).abs()[w>0].quantile(.5))
    q=regret_scale(y,w)
    b=cfg.rows(keep)
    x,p,y,w,direction=[v[keep] for v in (x,p,y,w,direction)]
    h,a,mu0=replay(core,x)
    drift=core.head_drift.requires_grad_(True)
    ids=torch.randint(len(x),(300,24),generator=torch.Generator().manual_seed(seed+1))[:50]
    torch.manual_seed(seed)
    probe=ContrastProbe(x,mu0)
    detached=copy.deepcopy(probe)
    opt=torch.optim.AdamW([{'params':drift.parameters(),'lr':1.e-4},
                           {'params':probe.parameters()},{'params':detached.parameters()}],lr=1.e-3,weight_decay=.001)
    for step,ix in enumerate(ids,1):
        opt.zero_grad(set_to_none=True)
        mu=means(core,x[ix,:,:128].reshape(-1,128).contiguous(),h[ix].reshape(-1,160),a[ix].reshape(-1,128,128))
        loss=asymmetric_loss(probe(x[ix],mu),p[ix],y[ix],w[ix],scale,q)
        loss=loss+anchor(mu,mu0[ix],probe.unit)+asymmetric_loss(detached(x[ix],mu0[ix]),p[ix],y[ix],w[ix],scale,q)
        extra=projected_loss(net,heads,x[ix],direction[ix],mu,b.rows(ix),y[ix],scale,q)
        total=loss+extra
        total.backward()
        for module in (drift,probe,detached):
            torch.nn.utils.clip_grad_norm_(module.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    net.requires_grad_(False)
    return probe, detached
