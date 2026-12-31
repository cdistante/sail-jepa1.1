"""Reproduce the two-stage decisions, authority curve, lower bound and paired metrics from the supplied data.
This independent comparison arm uses J-PAR. The deployed v1.1 uses primary.py.
"""
from pathlib import Path
import csv
import numpy as np
here = Path.cwd()
archive = np.load(here / 'commands.npz', allow_pickle=False)
panels = ('branches', 'supplement', 'coastal')


def view(panel):
    return {k[len(panel) + 1:]: archive[k] for k in archive.files if k.startswith(panel + '_')}


def basis(d):
    x, y = d['coordinates'].astype(float).transpose(2, 0, 1)
    return np.stack((x, y, x * x, x * y, y * y), axis=-1)


def thresholds(d):
    b = basis(d)
    denom = np.abs(b[:, :, None, :] - b[:, None, :, :]).max(-1)
    j = d['physical_cost'].astype(float)
    numerator = np.maximum(0, j[:, :, None] - j[:, None, :])
    req = np.divide(numerator, denom, where=denom > 0, out=np.zeros_like(numerator))
    same = d['commands'][:, :, None, 0] == d['commands'][:, None, :, 0]
    assert np.all(same.sum(-1) == 3)
    global_threshold = req.max(axis=-1)
    row_threshold = np.where(same, global_threshold[:, None, :], np.inf).min(axis=-1)
    column_threshold = np.where(same, req, 0).max(axis=-1)
    return np.maximum(row_threshold, column_threshold)


def floor(d, budget=.12):
    l = d['realized_cost'].astype(float)
    t = thresholds(d)
    return np.where(t <= budget + 1e-10, l, np.inf).min(-1) - l.min(-1)


def losses(d, policy):
    l = d['realized_cost'].astype(float)
    return l[np.arange(len(l)), d[policy]] - l.min(-1)


def keep(d, panel):
    return np.array([s == d['source_seed'] for s in (42, 43, 44)]) if panel == 'coastal' else np.ones_like(d['psd'], bool)


def screen(grid, raw):
    a = np.column_stack((np.ones(9), grid))
    full = np.vstack((a, [0., 0., 0., 0., 0., np.sqrt(.015) * 2]))
    coef = np.linalg.lstsq(full, np.r_[raw - raw.mean(), 0.], rcond=None)[0][1:]
    v, q = np.linalg.eigh([[2 * coef[2], coef[3]], [coef[3], 2 * coef[4]]])
    H = (q * np.clip(v, 0, None))@q.T
    coef[2:] = [H[0, 0] / 2, H[0, 1], H[1, 1] / 2]
    err = grid@coef - raw
    if np.std(err) > .020 or abs(coef).max() < 1.e-7:
        coef[:] = 0.
    return coef / max(1., np.abs(coef).sum() / .12)


def verify():
    reference = list(csv.DictReader((here / 'summary.csv').open()))
    ns = nc = na = 0
    for p in panels:
        d = view(p)
        n = len(d['index'])
        assert n in (36, 360, 181)
        b = basis(d)
        j = d['physical_cost'].astype(float)
        k = keep(d, p)
        offsets = {}
        for head in ('w', 'f'):
            beta = np.array([[screen(b[i], v) for i, v in enumerate(row)]
                             for row in d[head + '_raw']])
            assert np.allclose(beta, d[head + '_beta'][:, :, 1:], rtol=0, atol=2e-8)
            corr = np.einsum('ijk,lik->lij', b, beta)
            assert np.allclose(corr, d[head + '_applied'], rtol=0, atol=2e-8)
            assert np.abs(beta).sum(-1).max() <= .120000000001
            ns += n * 3
            nc += int(np.sum(np.abs(beta).sum(-1) > .12 - 1e-9))
            offsets[head] = corr
        first = (j + offsets['w']).argmin(-1)
        rudders = d['commands'][:, :, 0]
        same = rudders[None, :, :] == rudders[np.arange(n), first][..., None]
        selected = np.where(same, j + offsets['f'], np.inf).argmin(-1)
        assert np.array_equal(selected, d['psd'])
        na += int(k.sum())
        rmin = floor(d)
        for pol in ['physics', 'sigreg', 'weakq', 'weighted', 'sequential', 'asym', 'psd']:
            reg = losses(d, pol)[k]
            ref = next(r for r in reference if r['panel'] ==
                       p and r['arm'] == pol and r['seed'] == 'all')
            assert len(reg) == int(ref['n']) and (reg <= 1e-6).sum() == int(ref['hits'])
            assert abs(float(ref['mean_regret']) - reg.mean()) < 1.e-8
        assert np.all(losses(d, 'psd') >= rmin - 1e-8)
        avg = losses(d, 'psd')[k].mean()
        print(p, 'decisions', k.sum(), 'mean', avg, 'floor',
              rmin.mean(), 'fraction', rmin.mean() / avg)
        t = thresholds(d)
        costs = d['realized_cost']
        optimal = costs - costs.min(axis=1, keepdims=True) <= 1.e-6
        best_req = np.where(optimal, t, np.inf).min(-1)
        for cap in [0, .012, .024, .06, .12, .24]:
            print(' cap %.3f  lower bound %.7f  excluded states %d' %
                  (cap, floor(d, cap).mean(), (best_req > cap + 1e-10).sum()))
        if p == 'supplement':
            days = np.array([str(t)[:10] for t in d['utc']])
            for pol in ['sigreg', 'weakq', 'asym', 'sequential']:
                delta = losses(d, 'psd') - losses(d, pol)
                daily = np.array([delta[:, days == x].mean() for x in np.unique(days)])
                assert abs(daily.mean() - delta.mean()) < 1e-9
                print(' PSD minus', pol, delta.mean(), 'favorable days',
                      (daily < 0).sum(), 'differences by day', daily)
            for cond in np.unique(d['condition']):
                take = d['condition'] == cond
                print(cond, [(a, round(float(losses(d, a)[:, take].mean()), 6), int(
                    (losses(d, a)[:, take] <= 1e-6).sum())) for a in ('physics', 'sigreg', 'asym', 'psd')])
    assert (ns, nc, na) == (3462, 319, 1369)
    print('Verified', ns, 'stage fits,', nc, 'at the cap and', na, 'primary decisions.')


if __name__ == '__main__':
    verify()
