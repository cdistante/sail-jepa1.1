"""Independent primary-arm check. Rebuild the December estimates and check interval endpoints."""
import csv
from pathlib import Path
import numpy as np
from verify import view as old, screen, basis, keep, floor, losses
root = Path.cwd()
raw = np.load(root / 'v11.npz', allow_pickle=False)


def view(p):
    d = old(p)
    for name in ['r_raw', 'r_applied', 'r_beta', 'f_raw', 'f_applied', 'f_beta', 'final', 'first']:
        d[name.replace('r_', 'w_') if name.startswith('r_') else name] = raw[p + '_' + name]
    d['plus'] = d['psd']
    d['psd'] = d['final']
    return d


def validate():
    cap = 0
    for p in ['branches', 'coastal', 'supplement']:
        d = view(p)
        b = basis(d)
        j = d['physical_cost'].astype(float)
        n = len(b)
        for h in ('w', 'f'):
            beta = np.array([[screen(b[i], v) for i, v in enumerate(row)] for row in d[h + '_raw']])
            assert np.allclose(beta, d[h + '_beta'][:, :, 1:], rtol=0, atol=2e-8)
            assert np.allclose(np.einsum('ijk,lik->lij', b, beta),
                               d[h + '_applied'], rtol=0, atol=2e-8)
            assert np.abs(beta).sum(-1).max() <= .120000000001
            cap += np.sum(abs(beta).sum(-1) > .12 - 1e-9)
        first = (j + d['w_applied']).argmin(-1)
        same = d['commands'][None, :, :, 0] == d['commands'][np.arange(n), first, 0][..., None]
        assert np.array_equal(np.where(same, j + d['f_applied'], np.inf).argmin(-1), d['psd'])
        assert np.array_equal(first, d['first'])
        r = losses(d, 'psd')
        k = keep(d, p)
        print(p, 'n/hits/regret', k.sum(), (r[k] <= 1e-6).sum(), r[k].mean(), 'floor and ratio', floor(
            d).mean(), floor(d).mean() / r[k].mean(), 'hits all', (r <= 1e-6).sum())
        assert np.all(r >= floor(d)[None] - 1e-8)
        print('diff to physics, improved, worse', np.sum((d['psd'] != d['physics'])[
              k]), (r[k] < losses(d, 'physics')[k]).sum(), (r[k] > losses(d, 'physics')[k]).sum())
        if p != 'coastal':
            i, s = (15, 2) if p == 'branches' else (258, 0)
            print('example', d['psd'][:, i], d['plus'][:, i], r[:, i], np.round(
                (j + d['w_applied'][s])[i], 5), np.round(j[i], 5), np.round(d['w_beta'][s, i], 4))
    print('Head caps', cap)
    ref = list(csv.DictReader((root / 'manuscript_stats/state_regret.csv').open()))
    assert [int(a['state']) for a in ref] == list(range(360))
    assert all(str(t) == row['utc'] for t, row in zip(d['utc'], ref))
    assert np.allclose(losses(d, 'plus').mean(
        0), [float(a['psd']) for a in ref], rtol=0, atol=1.e-8)
    means = r.mean(0)
    rng = np.random.default_rng(20261228)
    ids = rng.integers(0, 12, (20000, 12))
    days = np.array([a['utc'][:10] for a in ref])
    assert len(set(days)) == 12
    data = []
    for name, key in [('Physics', 'physics'), ('SIGReg', 'sigreg'), ('WeakQ', 'weakq'), ('PH Sequential', 'sequential'), ('PH Asymmetric', 'asym'), ('PH PSD + J-PAR', 'psd'), ('Regression only', 'regression'), ('WeakQ-Residual', 'residual')]:
        x = means - np.array([float(a[key]) for a in ref])
        daily = np.array([x[days == day].mean() for day in sorted(set(days))])
        assert abs(daily.mean() - x.mean()) < 1.e-10
        lo, hi = np.quantile(daily[ids].mean(1), [.025, .975])
        d1 = np.delete(x, 258).mean()
        print(name, *np.round([x.mean(), lo, hi, d1], 7))
        data.append([name, x.mean(), lo, hi, d1])
    return data


if __name__ == '__main__':
    with open(root / 'v11_intervals.csv', newline='') as f:
        rows = list(csv.reader(f))[1:]
    for row, check in zip(rows, validate(), strict=True):
        assert row[0] == check[0]
        np.testing.assert_allclose(np.array(row[1:], dtype=float), check[1:], rtol=0., atol=1e-10)
