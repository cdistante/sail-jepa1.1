"""Reproduce the historical PH Asymmetric and matched PH PSD drift fits using archived training embeddings.

Run with --export only in the full workspace to extract training inputs.
The verification archive requires Python, CPU PyTorch and NumPy only.
All six drift and auxiliary probe checkpoints are checked bit for bit.
"""
import argparse
import copy
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
import torch
from world.sail_ph_pairrank import I,J,normalized,prepare,PairReadout
from world.sail_jepa import PhysicsProbe
from world.sail_ph_psd import projected_loss
from world.sail_ph_asym import regret_scale,asymmetric_loss
from world.sail_ph_latentcost import ContrastProbe,anchor,means
from world.sail_port_hamiltonian import VariationalPortHamiltonianJEPA

RUN=Path('runs/sail-ph-psd-20261229')
OLD=Path('runs/sail-ph-asym-20261229')
DATA=RUN/'refit_inputs.npz'
INFO=RUN/'refit_provenance.json'
SEEDS=(42,43,44)
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_text())
def load(p):
    return torch.load(p,weights_only=True,map_location='cpu')

def export(plan):
    source=Path('runs/sail-v2-20261219/study/data/train.npz')
    files={str(source):plan['development']['train']['file']}
    assert digest(source)==files[str(source)]
    with np.load(source,allow_pickle=False) as z:
        arrays={k:z[k] for k in ('commands','nominal_cost','cost','direction')}
    for seed in SEEDS:
        path=Path(f'runs/sail-ph-correction-20261228/residual/fit_{seed}/features.npz')
        files[str(path)]=plan['features'][str(seed)]
        assert digest(path)==files[str(path)]
        with np.load(path,allow_pickle=False) as z:
            x=z['train_x']
            assert x.shape==(1200,9,199)
            np.testing.assert_array_equal(x[:,:,:130],np.broadcast_to(x[:,0:1,:130],x[:,:,:130].shape))
            np.testing.assert_array_equal(z['train_y'],arrays['cost'].astype(float)-arrays['nominal_cost'].astype(float))
            arrays[str(seed)]=x[:,:,:135].copy()
            np.testing.assert_array_equal(x[:,:,130:135],arrays[str(SEEDS[0])][:,:,130:135])
    if not DATA.exists():np.savez_compressed(DATA,**arrays)
    with np.load(DATA,allow_pickle=False) as data:
        assert set(data)==set(arrays)
        for k,v in arrays.items():np.testing.assert_array_equal(data[k],v)
    obj=dict(inputs=digest(DATA),sources=files,design=digest(RUN/'design.json'),
             features='Training only. Columns 0:135 contain the initial PH embedding, relative bearing and five command terms. Unit directions, candidate angles, nominal costs and realized costs come from the same 1,200 training grids. The frozen decoder regenerates columns 135:199 from the four forecast means.')
    if INFO.exists():assert read(INFO)==obj
    else:INFO.write_text(json.dumps(obj,indent=2)+'\n')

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

def frozen_readouts(plan,seed):
    path=next(k for k in plan['parents'] if f'jdelta_seed{seed}/' in k)
    assert digest(path)==plan['parents'][path]
    net=torch.nn.Module()
    net.physics=PhysicsProbe(128)
    state=load(path)['state_dict']
    net.physics.load_state_dict({k.split('.',1)[1]:v for k,v in state.items() if k.startswith('physics_probe.')})
    net.eval().requires_grad_(False)
    heads=[]
    files=read(OLD/'replay_design.json')['files']
    for label in ('pairweight','rfweight'):
        path=Path(f'runs/sail-ph-{label}-20261228/head_{seed}.pt')
        assert digest(path)==files[str(path)]==plan['archives'][str(path)]
        head=PairReadout()
        head.load_state_dict(load(path)['state_dict'])
        heads.append(head.eval().requires_grad_(False))
    return net,tuple(heads)

def verify_seed(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan=read(RUN/'design.json')
    file=next(k for k in plan['parents'] if k.endswith(f'metric_{seed}/predictor.pt'))
    assert digest(file)==plan['parents'][file]
    core=VariationalPortHamiltonianJEPA().eval().requires_grad_(False)
    core.load_state_dict({k.removeprefix('core.'):v for k,v in load(file)['state_dict'].items()})
    with np.load(DATA,allow_pickle=False) as z:
        actions,p,t=[torch.from_numpy(z[name]).double() for name in ('commands','nominal_cost','cost')]
        x=torch.zeros(1200,9,199)
        x[:,:,:135]=torch.from_numpy(z[str(seed)])
        direction=torch.from_numpy(z['direction'])
    assert direction.shape==(1200,2)
    torch.testing.assert_close(direction.norm(dim=1),torch.ones(1200),rtol=0.,atol=2.e-6)
    net,heads=frozen_readouts(plan,seed)
    np.testing.assert_allclose(x[:,:,130:132],actions.numpy()/np.radians(15),rtol=0.,atol=2.e-7)
    config=prepare(normalized(actions),p,t)
    weights=config.weight
    eligible=weights>0
    s=float(((t-p)[:,I]-(t-p)[:,J]).abs()[eligible].quantile(.5))
    q=regret_scale(t,weights)
    keep=eligible.any(1)
    assert int(eligible.sum())==2309 and int(keep.sum())==499
    assert (s,q)==(plan['scale'],plan['q75'])
    config=config.rows(keep)
    x,p,t,w,direction=[v[keep] for v in (x,p,t,weights,direction)]
    h,a,base=replay(core,x)
    drift=core.head_drift.requires_grad_(True)
    orig=copy.deepcopy(drift.state_dict())
    ids=torch.randint(len(x),(300,24),generator=torch.Generator().manual_seed(seed+1))[:50]
    batch_hash=hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    assert sum(v.numel() for v in core.parameters() if v.requires_grad)==20608
    for folder in (OLD,RUN):
        selection=read(folder/'selection.json')
        assert selection['design']==digest(folder/'design.json') and selection['step']==50
        record,=[r for r in selection['fits'] if r['seed']==seed]
        path=folder/record['file']
        assert digest(path)==record['sha256']
        ck=load(path)
        assert ck['step']==record['step']==50 and ck['seed']==seed
        assert ck['design']==digest(folder/'design.json')
        assert ck['batches']==batch_hash==record['batches']
        drift.load_state_dict(orig)
        torch.manual_seed(seed)
        probe=ContrastProbe(x,base)
        control=copy.deepcopy(probe)
        opt=torch.optim.AdamW([{'params':drift.parameters(),'lr':1.e-4},
                               {'params':probe.parameters()},{'params':control.parameters()}],
                              lr=1.e-3,weight_decay=.001)
        for ix in ids:
            opt.zero_grad(set_to_none=True)
            mu=means(core,x[ix,:,:128].reshape(-1,128).contiguous(),h[ix].reshape(-1,160),a[ix].reshape(-1,128,128))
            loss=asymmetric_loss(probe(x[ix],mu),p[ix],t[ix],w[ix],s,q)
            loss=loss+anchor(mu,base[ix],probe.unit)+asymmetric_loss(control(x[ix],base[ix]),p[ix],t[ix],w[ix],s,q)
            if folder==RUN:
                loss=loss+projected_loss(net,heads,x[ix],direction[ix],mu,config.rows(ix),t[ix],s,q)
            loss.backward()
            for model in (drift,probe,control):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        for k,model in [('drift',drift),('probe',probe),('control',control)]:
            actual=model.state_dict()
            assert set(actual)==set(ck[k])
            for name,v in actual.items():torch.testing.assert_close(v,ck[k][name],rtol=0,atol=0)
        if folder==OLD:
            historical=ck
        else:
            assert historical['parent']==ck['parent']
            torch.testing.assert_close(ck['control'],historical['control'],rtol=0.,atol=0.)
            assert not torch.equal(ck['drift']['weight'],historical['drift']['weight'])
        print(seed,folder.name,'all drift, probe and detached-control tensors reproduced exactly',flush=True)
    return seed

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',action='store_true')
    parser.add_argument('--workers',type=int,choices=(1,2,3),default=1)
    args=parser.parse_args()
    if not __debug__:raise RuntimeError('Assertions required')
    assert digest(OLD/'design.json')=='56408c17ecdac3eec4a4a7ee957b3d561b9635ef1c822662da1ca7c92c9fea86'
    assert digest(OLD/'selection.json')=='a3d4313d5b3d76bdee29bb4c9205256700aa6aee4e3642bbcb786c6cf59690a1'
    assert digest(OLD/'replay_design.json')=='975131403042bf056310c0089dc1e6085589e451ca6a2752726d2b55a70383cc'
    assert digest(RUN/'design.json')=='216e27927bd9ca5bed42c4fe14b85b64779b47cce4aca8ddc8ca17dc73240697'
    assert digest(RUN/'selection.json')=='f5e58e2eae4ee1aff0c0d03b565025e05201fcd30f57d6596e5cb44c79a40bbc'
    if args.export:export(read(RUN/'design.json'))
    assert digest(DATA)==read(INFO)['inputs']=='c0d39934cbf313e9f8e4d50e0c3f37016f3716b4aee2cf11b949489b1f7c5c85'
    assert digest(RUN/'design.json')==read(INFO)['design']
    if args.workers==1:
        for seed in SEEDS:verify_seed(seed)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            checked=tuple(pool.map(verify_seed,SEEDS))
            assert checked==SEEDS
