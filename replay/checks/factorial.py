"""Reproduce the factorial comparisons from sealed choices and held-command outcomes."""
import csv, io, json, itertools, hashlib
from pathlib import Path
import numpy as np
B = Path.cwd() / 'final/factorial'
data = Path.cwd() / 'commands.npz'


def digest(f): return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f): return json.loads(f.read_text())


assert digest(B / 'design.json') == read(B / 'fit.json')['design']
assert digest(B / 'fit.json') == read(B / 'decide.json')['fit']
parent = [42, 43, 44]
arms = ['base', 'extra', 'filter', 'both', 'historical']
assert read(B / 'design.json')['arms'] == arms
with np.load(data, allow_pickle=False) as g:
    summaries = []
    effects = []
    table = []
    for panel in ['branches', 'supplement', 'coastal']:
        key = lambda n: g[panel + '_' + n]
        truth = key('realized_cost')
        n = len(truth)
        dates = np.array([str(x)[:10] for x in key('utc')])
        src = key('source_seed')
        raw = np.full((3, 3, 5, n), np.nan)
        for i, s in enumerate(parent):
            file = B / f'picks_{s}.npz'
            assert digest(file) == read(B / 'decide.json')['picks'][i]
            keep = (src == 0) | (src == s)
            with np.load(file) as p:
                for j, rng in enumerate((s, s + 100, s + 200)):
                    for k, arm in enumerate(arms):
                        chosen = p[f'{panel}_{rng}_{arm}']
                        if not j and k == 4:
                            with np.load(data.parent / 'v11.npz') as v:
                                np.testing.assert_array_equal(chosen, v[panel + '_final'][i])
                        regret = truth[np.arange(n), chosen] - truth.min(1)
                        raw[i, j, k, keep] = regret[keep]
                        summaries.append(dict(panel=panel, arm=arm, parent=s, refit=rng, n=int(
                            keep.sum()), hits=int((regret[keep] <= 1e-6).sum()), regret=regret[keep].mean()))
        for k, arm in enumerate(arms):
            vals = raw[:, :, k]
            table.append(dict(panel=panel, arm=arm, original_mean=np.nanmean(vals[:, 0]), hits3=int((vals[:, 0] <= 1e-6).sum()), n3=int(np.isfinite(vals[:, 0]).sum()), mean9=np.nanmean(
                vals), hits9=int((vals <= 1e-6).sum()), n9=int(np.isfinite(vals).sum()), min9=np.nanmin(np.nanmean(vals, axis=2)), max9=np.nanmax(np.nanmean(vals, axis=2))))
        if panel != 'supplement':
            continue
        assert np.isfinite(raw).all() and len(set(dates)) == 12
        pos = np.flatnonzero(key('index') == 258)
        assert len(pos) == 1
        print('Influential', pos, dates[pos])
        A, L, E, LE, H = np.moveaxis(raw, 2, 0)
        diffs = {'loss, broad': L - A, 'eligibility, no loss': E - A, 'loss, narrow': LE - E, 'eligibility, with loss': LE - L,
                 'loss main': (L - A + LE - E) / 2, 'eligibility main': (E - A + LE - L) / 2, 'interaction': LE - E - L + A,
                 'historical vs base': H - A, 'historical vs unrestricted loss': H - L}
        for name, dd in diffs.items():
            state = dd.mean((0, 1))
            rng = np.random.default_rng(20261230)
            blocks = np.array([state[dates == d].mean() for d in sorted(set(dates))])
            sim = blocks[rng.integers(12, size=(20000, 12))].mean(1)
            lo, hi = np.percentile(sim, [2.5, 97.5])
            signs = np.array(list(itertools.product([-1, 1], repeat=12)))
            val = np.mean(np.abs(signs@blocks) >= abs(blocks.sum()) - 1.e-12)
            effects.append(dict(contrast=name, delta=state.mean(), low=lo, high=hi, no258=np.delete(state, pos).mean(), mean3=dd[:, 0].mean(
            ), p=val, lower=int((dd.mean(-1) < 0).sum()), tie=int((dd.mean(-1) == 0).sum()), higher=int((dd.mean(-1) > 0).sum())))
        adj = 0.
        for j, r in enumerate(sorted(effects, key=lambda x: x['p'])):
            adj = min(1., max(adj, r['p'] * (len(effects) - j)))
            r['holm'] = adj
for name, rows in [('fits', summaries), ('summary', table), ('contrasts', effects)]:
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    dest = B / (name + '.csv')
    assert dest.is_file()
    if dest.exists():
        with dest.open() as f:
            saved = list(csv.DictReader(f))
            assert len(rows) == len(saved)
            for x, y in zip(rows, saved):
                for k, v in x.items():
                    if isinstance(v, str):
                        assert y[k] == v
                    else:
                        assert abs(float(y[k]) - float(v)) < 1e-10
    if name != 'fits':
        print(stream.getvalue())
