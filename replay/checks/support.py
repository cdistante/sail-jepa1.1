"""Recompute the support and cost diagnostics using certified candidate-stage labels.

The separate certificates module checks all stored witnesses.
"""
from pathlib import Path
import numpy as np
import csv, gzip, hashlib, json, sys

base = Path.cwd()
src = ['commands.npz', 'v11.npz', 'manuscript_bound/stage_certificates.jsonl.gz',
       'aligned_moments.csv', 'vector/recent/published.csv', 'vector/historical/published.csv']
out = {'input_sha256': {k: hashlib.sha256((base / k).read_bytes()).hexdigest() for k in src}}
c = np.load(base / src[0], allow_pickle=False)
q = np.load(base / src[1], allow_pickle=False)
with gzip.open(base / src[2], 'rt') as f:
    cert = {(d['panel'], int(d['state']), d['stage'], d['command']): d['kind'] == 'retain'
            for d in map(json.loads, f)}
assert len(cert) == 10386
seeds = (42, 43, 44)
for p in ('branches', 'supplement', 'coastal'):
    def view(k): return c[p + '_' + k]

    def ph(k): return q[p + '_' + k]
    J = view('physical_cost').astype(float)
    L = view('realized_cost').astype(float)
    r = L - L.min(1, keepdims=True)
    n, m = J.shape
    x, y = view('coordinates').astype(float).transpose(2, 0, 1)
    phi = np.stack([x, y, x * x, x * y, y * y], axis=-1)
    gap = J[:, :, None] - J[:, None, :]
    allow = gap <= .12 * np.abs(phi[:, :, None, :] - phi[:, None, :, :]).max(-1) + 1e-10
    rudder = view('commands')[:, :, 0]
    same = rudder[:, :, None] == rudder[:, None, :]

    def seq(global_ok, row_ok):
        return (same & global_ok[:, None, :]).any(2) & row_ok

    def mask(stage):
        return np.array([[cert[p, int(i), stage, k] for k in range(m)] for i in view('index')])
    global_ok = allow.all(2)
    stage_ok = seq(global_ok, (allow | ~same).all(2))
    one_cert = mask('rudder')
    two_cert = seq(one_cert, mask('flap'))
    assert np.all(~global_ok | stage_ok) and np.all(~one_cert | two_cert)
    assert np.all(~two_cert | stage_ok)
    i = np.arange(n)
    a = (J + ph('r_applied')).argmin(-1)
    b = np.where(same[i, a], J + ph('f_applied'), np.inf).argmin(-1)
    assert np.array_equal(a, ph('first')) and np.array_equal(b, ph('final'))
    keep = (np.array([s == view('source_seed') for s in seeds])
            if p == 'coastal' else np.ones_like(b, bool))
    assert np.all(two_cert[i, b][keep]) and np.all(one_cert[i, a][keep])

    def stats(x):
        floor = np.where(x, r, np.inf).min(1)
        return dict(candidates=int(x.sum()), blocked=int((floor > 1e-6).sum()),
                    floor=float(floor.mean()), outside=int((~x[i, b] & keep).sum()))
    result = out[p] = {'states': n, 'trials': int(keep.sum()), 'uniform': stats((gap <= .24 + 1e-10).all(2)),
                       'global_pair': stats(global_ok), 'staged_pair': stats(stage_ok),
                       'global_cert': stats(one_cert), 'staged_cert': stats(two_cert)}
    for label, idx in [('nominal', np.broadcast_to(J.argmin(1), a.shape)), ('stage1', a), ('both', b)]:
        rr = r[i, idx][keep]
        result[label] = {'hits': int((rr <= 1e-6).sum()), 'regret': float(rr.mean())}
    delta = (r[i, b] - r[i, a])[keep]
    result['second_head'] = {'changed': int((a[keep] != b[keep]).sum()), 'improved': int((delta < 0).sum()),
                             'worse': int((delta > 0).sum()), 'regret_difference': float(delta.mean())}
    result['switches'] = []
    for h, t in np.argwhere(keep & (a != b)):
        k, l = int(a[h, t]), int(b[h, t])
        result['switches'].append(dict(seed=seeds[h], state=int(view('index')[t]), utc=str(view('utc')[t]),
                                       first_deg=np.rad2deg(
                                           view('commands')[t, k].astype(float)).tolist(),
                                       final_deg=np.rad2deg(
                                           view('commands')[t, l].astype(float)).tolist(),
                                       first_regret=float(r[t, k]), final_regret=float(r[t, l])))
    if p == 'supplement':
        diff = r[i, b].mean(0) - r[i, J.argmin(1)]
        hold = np.array([str(s)[:10] in ('2026-12-15', '2026-12-16') for s in view('utc')])
        assert hold.sum() == 60
        result['compare_nominal_by_state'] = {'better': int((diff < -1e-10).sum()), 'worse': int((diff > 1e-10).sum()),
                                              'tied': int((abs(diff) <= 1e-10).sum()), 'fraction_net_gain_dec15_16': float(diff[hold].sum() / diff.sum()),
                                              'difference_without_dec15_16': float(diff[~hold].mean())}


def rows(path):
    with (base / path).open() as f:
        return list(csv.DictReader(f))


nav = rows(src[3])
assert len(nav) == 180
key = lambda x: (x['day'], x['route'], int(x['seed']))
done = lambda x: x['status'] == 'completed'
arms = {a: {key(x): x for x in nav if x['arm'] == a} for a in sorted(set(x['arm'] for x in nav))}
assert all(len(u) == 30 and set(u) == set(arms['off']) for u in arms.values())
joint = [k for k in arms['off'] if all(done(u[k]) for u in arms.values())]
out['six_way_joint'] = len(joint)
out['voyages'] = {a: dict(finished=sum(map(done, u.values())), captures=sum(int(x['hits']) for x in u.values()),
                          joint_h=sum(float(u[k]['duration_s']) for k in joint) / 3600) for a, u in arms.items()}
prior = rows(src[4]) + rows(src[5])
pub = {(x['day'], x['route']): x for x in prior}
assert len(pub) == len(prior) == 10
shared = [k for k in pub if done(pub[k]) and all(done(arms['off'][k + (s,)]) for s in seeds)]


def summary(u):
    return {'finishes': sum(map(done, u.values())), 'captures': sum(int(x['hits']) for x in u.values()),
            'joint_hours': sum(float(u[k]['duration_s']) for k in shared) / 3600}


out['released_v1_in_shared_discrete_interface'] = {'joint': len(shared), 'published': summary(pub)}
for s in seeds:
    out['released_v1_in_shared_discrete_interface'][str(s)] = summary(
        {k: arms['off'][k + (s,)] for k in pub})
print(json.dumps(out, indent=2))
