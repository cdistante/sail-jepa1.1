"""Rebuild v1 and released v1 selections and compare with the new model."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import numpy as np
import csv, json, hashlib, itertools
root = Path.cwd() / 'final/v1'
ref = Path.cwd()


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


protocol = json.loads((root / 'protocol.json').read_text())
assert __debug__ and protocol['command_digest'] == sha(ref / 'commands.npz')
assert protocol['primary_digest'] == sha(ref / 'v11.npz')
for f, h in json.loads((root / 'receipts.json').read_text()).items():
    assert Path(f).name == f and sha(root / f) == h
c = np.load(ref / 'commands.npz', allow_pickle=False)
v = np.load(ref / 'v11.npz', allow_pickle=False)
q = np.load(root / 'choices.npz', allow_pickle=False)
with (root / 'summary.csv').open() as f:
    stats = {(r['panel'], r['method'], r['seed']): r for r in csv.DictReader(f)}


def apply(xy, values):
    x, y = xy.T
    design = np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])
    b = np.linalg.lstsq(np.vstack([design, [0, 0, 0, 0, 0, 2 * np.sqrt(.015)]]),
                        np.r_[values - values.mean(), 0.], rcond=None)[0]
    D, P = np.linalg.eigh([[2 * b[3], b[4]], [b[4], 2 * b[5]]])
    H = (P * D.clip(min=0.))@P.T
    b[0] = 0.
    b[3:] = [.5 * H[0, 0], H[0, 1], .5 * H[1, 1]]
    b /= max(1., np.abs(b).sum() / .12) if np.std(values - design@b) <= .020 else np.inf
    if np.abs(b).max() < 1.e-7:
        b[:] = 0.
    return b, design@b


seeds = (42, 43, 44)
for p in ('branches', 'supplement', 'coastal'):
    def get(label): return c[p + '_' + label]
    J = get('physical_cost').astype(float)
    L = get('realized_cost').astype(float)
    n = len(J)
    r = L - L.min(1, keepdims=True)
    mask = np.array([get('source_seed') == s for s in seeds]
                    ) if p == 'coastal' else np.ones((3, n), bool)
    by_model = dict(v1=q[p + '_v1'], released=q[p + '_released'][None, :], v11=v[p + '_final'])
    for j, key in enumerate(['jepa_seed' + str(s) for s in seeds] + ['released']):
        src = lambda k: q[p + '_' + key + '_' + k]
        bc = [apply(x.astype(float), u.astype(float))
              for x, u in zip(get('coordinates'), src('raw'))]
        score = J + np.array([a[1] for a in bc])
        np.testing.assert_allclose(np.array([a[0] for a in bc]), src('coeff'), atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(score, src('scores'), atol=1.e-10, rtol=0.)
        np.testing.assert_array_equal(score.argmin(1), src('choice'))
        np.testing.assert_array_equal(score.argmin(
            1), by_model['v1'][j] if j < 3 else by_model['released'][0])
    losses = {label: r[np.arange(n), idx] for label, idx in by_model.items()}
    for label, rr in losses.items():
        vals = rr.flatten() if label == 'released' else rr[mask]
        row = stats[p, label, 'all']
        assert len(vals) == int(row['n']) and (vals <= 1.e-6).sum() == int(row['hits'])
        assert abs(vals.mean() - float(row['regret'])) < 1e-12
        print(p, label, int(row['hits']), len(vals), vals.mean())
    if p != 'supplement':
        continue
    days = np.array([s[:10] for s in get('utc')])
    assert len(set(days)) == 12
    draws = np.random.default_rng(20261228).integers(0, 12, (20000, 12))
    signs = np.array(list(itertools.product([-1, 1], repeat=12)))
    for label in ('v1', 'released'):
        diff = (losses['v11'] - losses[label]).mean(0)
        dates = np.array([diff[days == day].mean() for day in sorted(set(days))])
        assert abs(dates.mean() - diff.mean()) < 1.e-11
        lo, hi = np.percentile(dates[draws].mean(1), [2.5, 97.5])
        pvalue = (abs((signs * dates).mean(1)) >= abs(diff.mean()) - 1.e-12).mean()
        print('v1.1 minus', label, 'December mean, date interval, omit 258, exact sign p (unadjusted), lower/same/higher days',
              diff.mean(), lo, hi, np.delete(diff, 258).mean(), pvalue,
              int((dates < -1e-12).sum()), int((abs(dates) <= 1e-12).sum()), int((dates > 1.e-12).sum()))
        loo = (dates.sum() - dates) / (len(dates) - 1)
        seeds_delta = (losses['v11'] - losses[label]).mean(1)
        print('relative percent / leave-one-date-out range / paired seed deltas / largest favorable state and net share',
              100 * diff.mean() / losses[label].mean(), loo.min(), loo.max(), seeds_delta, diff.argmin(), diff.min() / diff.sum())
