"""Regenerate the final matched grid contrasts. NumPy only. Compare with the deposited tables."""
from pathlib import Path
import numpy as np, csv, itertools
fd = Path.cwd() / 'final'
r = fd.parent
c = np.load(r / 'commands.npz')
q = np.load(r / 'v11.npz')


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def record(name, A):
    f = fd / name
    stored = rows(f)
    assert len(stored) == len(A)
    for a, b in zip(stored, A):
        for k, v in b.items():
            if isinstance(v, str):
                assert a[k] == v
            else:
                assert abs(float(a[k]) - float(v)) < 1e-10


seeds = (42, 43, 44)
grid = []
paired = []
daily = []
for p in ('branches', 'supplement', 'coastal'):
    def x(key): return c[p + '_' + key]

    def pickset(f, key):
        with np.load(fd / f) as z:
            return z[p + '_' + key]
    L = x('realized_cost').astype(float)
    i = np.arange(len(L))
    R = L - L.min(axis=1, keepdims=True)
    mask = np.array([(x('source_seed') == s) | (x('source_seed') == 0) for s in seeds])
    assert mask.sum() == dict(branches=108, supplement=1080, coastal=181)[p]
    baseline = q[p + '_final']
    assert np.array_equal(baseline, pickset('single/picks.npz', 'off'))
    dec = {'v1.1': baseline, 'v1 refits': pickset('v1/choices.npz', 'v1'),
           'v1 released': pickset('v1/choices.npz', 'released'),
           'Learned Q, no applied loss': np.stack([pickset('factorial/picks_%s.npz' % s, str(s) + '_base') for s in seeds]),
           'Identity metric': pickset('identity/picks.npz', 'identity'),
           'Single head': pickset('single/picks.npz', 'single'),
           'First score only': q[p + '_first'], 'Physical': np.broadcast_to(x('physical_cost').argmin(-1), baseline.shape),
           'J-PAR on': x('psd')}
    dec['Identity, matched steps'] = pickset('identity_fixed/picks.npz', 'identity')
    for k, j in dec.items():
        one = j.ndim == 1
        e = R[i, j]
        filt = np.ones_like(e, dtype=bool) if one else mask
        for s in (['all'] if one else [42, 43, 44, 'all']):
            y = e[filt] if s == 'all' else e[s - 42][mask[s - 42]]
            grid.append(dict(panel=p, method=k, seed=str(s), decisions=len(y),
                             hits=int((y <= 1e-6).sum()), regret=y.mean()))
        if p != 'supplement' or k == 'v1.1':
            continue
        dates = np.array([str(t)[:10] for t in x('utc')])
        delta = R[i, baseline] - e
        dv = delta.mean(0)
        blocks = np.array([dv[dates == d].mean() for d in sorted(set(dates))])
        assert len(blocks) == 12 and np.isclose(dv.mean(), blocks.mean())
        z = np.random.default_rng(20261228).integers(12, size=(20000, 12))
        lo, hi = np.percentile(blocks[z].mean(1), [2.5, 97.5])
        omit = (blocks.sum() - blocks) / 11.
        pm = np.array(list(itertools.product([-1, 1], repeat=12)))
        pval = np.mean(np.abs(pm@blocks) >= abs(blocks.sum()) - 1.e-12)
        paired.append(dict(comparator=k, difference=dv.mean(), lower=lo, upper=hi, omit_258=np.delete(dv, 258).mean(),
                           omit_date_low=omit.min(), omit_date_high=omit.max(), p_raw=pval,
                           changes=int((baseline != j).sum()), n_better=int((delta < -1.e-12).sum()), n_worse=int((delta > 1.e-12).sum())))
        daily.extend(dict(comparator=k, date=d, difference=b)
                     for d, b in zip(sorted(set(dates)), blocks))
        print(k, round(float(dv.mean()), 8), round(float(lo), 8), round(float(hi), 8))
record('matched_grids.csv', grid)
record('matched_intervals.csv', paired)
record('matched_dates.csv', daily)
