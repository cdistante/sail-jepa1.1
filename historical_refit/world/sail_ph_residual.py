"""A separate cost readout on a frozen PH metric model. No estimator is updated online."""
from math import radians
import torch
from torch import nn

L2=99.0
STEPS=4
FEATURES=128+2+5+4*8+4*8

@torch.no_grad()
def features(model, obs, commands, direction):
    """The only forecast inputs are the historical observation and the candidate actions."""
    if model.model.training or any(p.requires_grad for p in model.model.parameters()):
        raise ValueError('Frozen PH metric in evaluation mode required')
    z=model.encode(obs)
    n=len(z)
    if commands.shape!=(n,9,2) or direction.shape!=(n,2) or z.shape!=(n,128):
        raise ValueError('Expected full nine-command grids and unit directions')
    d=direction.to(z)
    if not torch.allclose(d.norm(dim=-1),torch.ones_like(d[:,0]),atol=2.e-6,rtol=0.):
        raise ValueError('Direction must be unit length')
    u=commands.to(z)/radians(15.)
    if u.abs().max()>1.00001: raise ValueError('Expected command angles in radians')
    actions=u.reshape(-1,1,2).expand(-1,STEPS,-1)
    pred=model.dynamics(z.repeat_interleave(9,0),actions)
    m=model.physics_distribution(pred).mean.reshape(n,9,STEPS,13)
    north,east=d[:,None,None].unbind(-1)
    along=32*(m[...,0]*north+m[...,1]*east)
    cross=32*(m[...,1]*north-m[...,0]*east)
    align=m[...,6]*north+m[...,5]*east
    off=m[...,5]*north-m[...,6]*east
    motion=torch.stack((along,cross,align,off,m[...,3],m[...,4],m[...,7],m[...,8]),-1).flatten(2)
    s,c=obs.telemetry[:,-1,5:7].to(z).unbind(-1)
    angle=torch.stack((c*d[:,0]+s*d[:,1],c*d[:,1]-s*d[:,0]),1)
    base=torch.cat([z,angle],1)[:,None].expand(-1,9,-1)
    r,f=u.unbind(2)
    design=torch.stack((r,f,r*r,r*f,f*f),2)
    x=torch.cat((base,design,motion,motion-motion.mean(1,keepdim=True)),2)
    if not torch.isfinite(x).all() or x.shape!=(n,9,FEATURES):raise ValueError('Invalid feature matrix')
    return x.detach()

class PhysicalResidual(nn.Module):
    """Shared nonlinear cost head. Its output replaces the old neural term."""
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(FEATURES))
        self.register_buffer('inv',torch.ones(FEATURES))
        self.net=nn.Sequential(nn.Linear(FEATURES,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.normal_(self.net[-1].weight,std=.005)
        nn.init.zeros_(self.net[-1].bias)

    @torch.no_grad()
    def normalize_from_train(self,x):
        self.mean.copy_(x.mean((0,1)))
        std=x.std((0,1))
        self.inv.copy_(torch.where(std>1.e-6,std.reciprocal(),0.))

    def forward(self,x):
        return self.net(((x.detach()-self.mean)*self.inv).clamp(-5,5)).squeeze(-1)

def objective(output,residual):
    """MSE in original cost units plus an L2 penalty on the actual scores.

    Subtract the constant residual second moment for numerical precision.
    The optimum is unchanged. Targets are unscaled and never clipped.
    """
    if output.shape!=residual.shape or output.ndim!=2 or output.shape[1]!=9:
        raise ValueError('Use one label per action')
    y=residual.detach().double()
    p=output.double()
    return ((1.+L2)*p.square()-2.*y*p).mean()
