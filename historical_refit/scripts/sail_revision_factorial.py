"""Post-review paired factorial of projected supervision and eligibility.
Inputs and training code are frozen in design.json. Each parent has three refits.
No held-out labels are available to fit(). Replay reads evaluation features only
after checkpoints have been sealed. The fit and scoring stages are separate.
"""
from scripts.check_ph_psd_refit import (torch, np, RUN, OLD, DATA, INFO, read, digest, load,
    VariationalPortHamiltonianJEPA, frozen_readouts, prepare, normalized, I, J, regret_scale,
    replay, copy, means, ContrastProbe, asymmetric_loss, anchor, projected_loss, hashlib,
    SEEDS, json, Path, ProcessPoolExecutor)
from world.sail_ph_psd import geometry, frozen_readout, correction, downside, F, decode
from world.sail_ph_sequential import select
import argparse
ROOT=Path("runs/sail-revision-factorial-20261230")
ARMS=('base','extra','filter','both','historical')
OFFSET=(0,100,200)
def seal(path,x):
    if path.exists():assert read(path)==x
    else:path.write_text(json.dumps(x,indent=2)+'\n')
def register():
    ROOT.mkdir(exist_ok=True,parents=True)
    assert digest(DATA)==read(INFO)['inputs']=='c0d39934cbf313e9f8e4d50e0c3f37016f3716b4aee2cf11b949489b1f7c5c85'
    assert digest(RUN/'design.json')==read(INFO)['design']=='216e27927bd9ca5bed42c4fe14b85b64779b47cce4aca8ddc8ca17dc73240697'
    assert digest(RUN/'selection.json')=='f5e58e2eae4ee1aff0c0d03b565025e05201fcd30f57d6596e5cb44c79a40bbc'
    design=read(RUN/'design.json')
    paths=[Path(__file__),Path('scripts/check_ph_psd_refit.py'),DATA,INFO,RUN/'design.json',
           *[Path('world/sail_ph_'+k+'.py') for k in ('psd','pairrank','asym','latentcost','sequential')]]
    seal(ROOT/'design.json',dict(arms=list(ARMS),parents=design['parents'],version=str(torch.__version__),
        source={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in paths},
        seeds={str(s):[s+i for i in OFFSET] for s in SEEDS},steps=50,batch=24,
        train='Original common 499-grid sampling frame. Keep anchors and scales. Eligibility filters all supervised pair losses in the 2x2. The historical fifth arm applies eligibility only to the extra term. Pairless grids keep their anchor. Detached probe is diagnostic only.',
        test='All original, December and source-matched coastal grids. Tenable conclusions conditional on three parent checkpoints. No model selection or tuning.'))
def broad_extra(net,heads,x,d,mu,b,t,s,q):
    feature=decode(net,x,d,mu)
    u,v=(correction(frozen_readout(h,feature),b) for h in heads)
    flap,limit,_=geometry(b)
    delta=torch.where(flap,v[:,I]-v[:,J],u[:,I]-u[:,J])
    base=b.physical[:,I]-b.physical[:,J]
    actual=t[:,I]-t[:,J]
    target=(actual-base).clamp(-limit,limit)
    penalty=F.smooth_l1_loss(delta/s,target/s,reduction='none')+downside(base+delta,actual,s,q)
    return (b.weight*penalty).sum(1).mean()
def init(seed):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    plan=read(RUN/'design.json')
    path=next(k for k in plan['parents'] if k.endswith(f'metric_{seed}/predictor.pt'))
    assert digest(path)==plan['parents'][path]
    core=VariationalPortHamiltonianJEPA().eval().requires_grad_(False)
    core.load_state_dict({k.removeprefix('core.'):v for k,v in load(path)['state_dict'].items()})
    net,heads=frozen_readouts(plan,seed)
    return plan,core,net,heads

def fit(seed):
    plan,core,net,heads=init(seed)
    with np.load(DATA,allow_pickle=False) as z:
        actions,p,t=[torch.from_numpy(z[name]).double() for name in ('commands','nominal_cost','cost')]
        x=torch.zeros(1200,9,199);x[:,:,:135]=torch.from_numpy(z[str(seed)])
        d=torch.from_numpy(z['direction'])
    config=prepare(normalized(actions),p,t)
    w=config.weight
    keep=(w>0).any(1)
    s=float(((t-p)[:,I]-(t-p)[:,J]).abs()[w>0].quantile(.5))
    q=regret_scale(t,w)
    assert (s,q)==(plan['scale'],plan['q75'])
    b=config.rows(keep)
    x,p,t,w,d=[v[keep] for v in (x,p,t,w,d)]
    _,_,narrow=geometry(b)
    assert int((w>0).sum())==2309 and int((narrow>0).sum())==2120 and len(x)==499
    h,a,base=replay(core,x)
    drift=core.head_drift.requires_grad_(True)
    orig=copy.deepcopy(drift.state_dict())
    checkpoints={}
    for offset in OFFSET:
        rng=seed+offset
        ids=torch.randint(len(x),(300,24),generator=torch.Generator().manual_seed(rng+1))[:50]
        for arm in ARMS:
            drift.load_state_dict(orig)
            torch.manual_seed(rng)
            probe=ContrastProbe(x,base);control=copy.deepcopy(probe)
            opt=torch.optim.AdamW([{'params':drift.parameters(),'lr':1.e-4},
                                {'params':probe.parameters()},{'params':control.parameters()}],
                                lr=1.e-3,weight_decay=.001)
            pairs=narrow if arm in ('filter','both') else w
            for ix in ids:
                opt.zero_grad(set_to_none=True)
                mu=means(core,x[ix,:,:128].reshape(-1,128).contiguous(),h[ix].reshape(-1,160),a[ix].reshape(-1,128,128))
                loss=asymmetric_loss(probe(x[ix],mu),p[ix],t[ix],pairs[ix],s,q)
                loss=loss+anchor(mu,base[ix],probe.unit)+asymmetric_loss(control(x[ix],base[ix]),p[ix],t[ix],w[ix],s,q)
                if arm in ('both','historical','extra'):
                    fn=broad_extra if arm=='extra' else projected_loss
                    loss=loss+fn(net,heads,x[ix],d[ix],mu,b.rows(ix),t[ix],s,q)
                loss.backward()
                for model in (drift,probe,control):torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            if offset==0 and arm in ('base','historical'):
                ref=load((OLD if arm=='base' else RUN)/f'drift_{seed}.pt')
                assert hashlib.sha256(ids.numpy().tobytes()).hexdigest()==ref['batches']
                for k,model in [('drift',drift),('probe',probe),('control',control)]:
                    torch.testing.assert_close(model.state_dict(),ref[k],rtol=0.,atol=0.)
            checkpoints[f'{rng}_{arm}']=copy.deepcopy(drift.state_dict())
        print(seed,rng,'five refits',flush=True)
    path=ROOT/f'drifts_{seed}.pt'
    if path.exists():torch.testing.assert_close(load(path),checkpoints,rtol=0.,atol=0.)
    else:torch.save(checkpoints,path)
    return dict(parent=seed,digest=digest(path),exact_controls=2,filtered_grids=int((narrow.sum(1)>0).sum()))
def decide(seed):
    from scripts.sail_ph_psd_replay import PANELS, BASE, SOURCES, project
    plan,core,net,heads=init(seed)
    lock=read(ROOT/'fit.json')
    path=ROOT/f'drifts_{seed}.pt'
    assert lock['design']==digest(ROOT/'design.json') and digest(path)==next(r['digest'] for r in lock['fits'] if r['parent']==seed)
    weights=load(path)
    output={}
    with torch.inference_mode(),np.load(BASE) as data, np.load(RUN/'picks.npz') as prev:
        for panel,n in PANELS.items():
            for split in plan['development'].values():
                for j,k in [('routes','route'),('dates','day')]:assert set(split[j]).isdisjoint(set(data[panel+'_'+k]))
            x=torch.from_numpy(data[f'{panel}_pairrank_{seed}_x'])
            p,coords,u=[data[panel+'_'+v] for v in ('physical_cost','coordinates','commands')]
            with np.load(SOURCES[panel]) as src:
                idx=data[panel+'_index'];np.testing.assert_array_equal(src['commands'][idx],u)
                d=torch.from_numpy(src['direction'][idx])
            assert x.shape==(n,9,199)
            h,a,_=replay(core,x)
            for k,params in weights.items():
                core.head_drift.load_state_dict(params)
                mu=torch.cat([means(core,x[ix,:,:128].reshape(-1,128).contiguous(),h[ix].reshape(-1,160),a[ix].reshape(-1,128,128)) for ix in torch.arange(n).split(8)])
                features=decode(net,x,d,mu)
                decisions=[]
                for head in heads:
                    raw=torch.cat([head(b) for b in features.split(1)])
                    res,error=project(p,coords,raw)
                    assert error<1.e-10
                    decisions.append(res['applied'])
                first,final=select(u,p,*decisions)
                if k in (f'{seed}_base',f'{seed}_historical'):
                    tag='asym' if k.endswith('_base') else 'psd'
                    np.testing.assert_array_equal(final,prev[panel+'_'+tag][seed-42])
                output[f'{panel}_{k}']=final
            print('Selected',panel,seed,flush=True)
    path=ROOT/f'picks_{seed}.npz'
    if path.exists():
        with np.load(path) as old:
            for k,v in output.items():np.testing.assert_array_equal(v,old[k])
    else:np.savez_compressed(path,**output)
    return digest(path)
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('stage',choices=('fit','decide'))
    mode=args.parse_args().stage
    register()
    with ProcessPoolExecutor(max_workers=3) as pool:
        if mode=='fit':seal(ROOT/'fit.json',dict(design=digest(ROOT/'design.json'),fits=list(pool.map(fit,SEEDS))))
        else:seal(ROOT/'decide.json',dict(fit=digest(ROOT/'fit.json'),picks=list(pool.map(decide,SEEDS))))
