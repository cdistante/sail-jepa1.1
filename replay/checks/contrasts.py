"""Reproduce the numerical results of supplementary Tables S4 to S7 from JSON Lines."""
from pathlib import Path
import itertools, json, numpy as np
root = Path.cwd() / 'paired-controls'


def read(name):
    with (root / (name + '.jsonl')).open(encoding='utf-8') as f:
        return [json.loads(row) for row in f]


def row(*args):
    print(' '.join(str(v) if not isinstance(
        v, (float, np.floating)) else f'{v:.6f}' for v in args))


truth = read('motion')
assert len(truth) == 384 and [(r['pair'], r['branch'])
                              for r in truth] == list(itertools.product(range(192), [0, 1]))


def errors(e):
    return [np.sqrt(np.mean(e[:, 2]**2)), np.sqrt(np.mean((e[:, :2]**2).sum(axis=1)))]


print('S4: predictor, seed, direct roll (degrees), direct position (m), paired roll, paired position')
for arm in ['metric', 'asym', 'psd']:
    values = []
    for seed in range(42, 45):
        e = np.array([v[arm + '_' + str(seed)] for v in truth]) - \
            np.array([v['truth'] for v in truth])
        values.append(errors(e) + errors(e[1::2] - e[::2]))
        row(arm, seed, *values[-1])
    row(arm, 'mean', *np.mean(values, axis=0))
    if arm == 'psd':
        np.testing.assert_allclose(np.mean(values, axis=0), [
                                   5.624550145055395, 6.88031732792783, 4.451485882435757, 4.3628799388775334], atol=1.e-10, rtol=0.)
methods = ['physics', 'sigreg', 'weakq', 'excess', 'weighted',
           'sequential', 'asym', 'psd', 'regression', 'residual']
actions = {}
for r in read('actions'):
    key = r['panel'], r['state']
    g = actions.setdefault(key, [])
    assert len(g) == r['action']
    g.append(r)
assert len(actions) == 577 and all(len(g) == 9 for g in actions.values())
policy = {}
for v in read('choices'):
    key = (v['panel'], v['state'], v['seed'])
    assert key not in policy
    policy[key] = v
assert len(policy) == 1369
panels = {}
for name, n in [('branches', 36), ('supplement', 360), ('coastal', 181)]:
    ids = sorted(i for p, i in actions if p == name)
    assert len(ids) == n
    values = {arm: [] for arm in methods}
    bounds = []
    for i in ids:
        g = actions[name, i]
        assert len({r['utc'] for r in g}) == 1
        L = np.array([r['realized'] for r in g])
        J = np.array([r['nominal'] for r in g])
        rud = np.array([r['rudder_deg'] for r in g])
        x, y = np.array([[r['x'], r['y']] for r in g]).T
        basis = np.array([x, y, x * x, x * y, y * y]).T
        B = .12 * np.max(np.abs(basis[:, None] - basis[None, :]), axis=-1)
        can_win = (J[:, None] - J[None, :]) <= B + 1e-10
        same = rud[:, None] == rud[None, :]
        allowed = np.array([np.any(can_win.all(1)[same[j]])
                            and np.all(can_win[j, same[j]]) for j in range(9)])
        bounds.append(L[allowed].min() - L.min())
        seeds = [s for s in [42, 43, 44] if (name, i, s) in policy]
        assert len(seeds) == (1 if name == 'coastal' else 3)
        for s in seeds:
            rec = policy[name, i, s]
            assert allowed[rec['psd']]
            assert rec['physics'] == int(J.argmin())
            for arm in methods:
                values[arm].append(L[rec[arm]] - L.min())
    a = {m: np.array(z).reshape(n, -1) for m, z in values.items()}
    panels[name] = a
    print('\n' + name + ': method, hits, decisions, mean regret')
    for arm in methods:
        row(arm, int((a[arm] <= 1.e-6).sum()), a[arm].size, a[arm].mean())
    row('Mean relaxed bound, excluded optima:', np.mean(
        bounds), int((np.array(bounds) > 1e-6).sum()))
    assert np.all(np.array(bounds)[:, None] <= a['psd'] + 1e-10)
a, b, c = [panels[k] for k in ['branches', 'supplement', 'coastal']]
for arm, hits in [('psd', [79, 782, 180]), ('residual', [79, 790, 175]), ('regression', [76, 783, 172])]:
    assert [int((x[arm] <= 1.e-6).sum()) for x in (a, b, c)] == hits
print('\nS5: method, seed, original hits, original mean, Dec hits, Dec mean, Dec regret above 1')
for k in ['sigreg', 'weakq', 'regression', 'residual', 'sequential', 'asym', 'psd']:
    for i in range(3):
        q, p = a[k][:, i], b[k][:, i]
        row(k, 42 + i, (q <= 1e-6).sum(), q.mean(), (p <= 1e-6).sum(), p.mean(), (p > 1).sum())
assert all({actions['supplement', t][0]['utc'][:10] for t in range(
    30 * i, 30 * (i + 1))} == {f'2026-12-{7 + i:02d}'} for i in range(12))
draws = np.random.default_rng(20261228).integers(0, 12, (20000, 12))
omitted = []
print('\nS6: reference, regret change, 2.5/97.5 percentiles, hit change (pp), lower/tied/higher days')
for k in ['sigreg', 'weakq', 'weighted', 'sequential', 'asym', 'regression', 'residual']:
    delta = (b['psd'] - b[k]).reshape(12, 30, 3).mean((1, 2))
    hits = 100 * ((b['psd'] <= 1e-6).astype(int) - (b[k] <= 1e-6).astype(int)).mean()
    lo, hi = np.percentile(delta[draws].mean(1), [2.5, 97.5])
    row(k, delta.mean(), lo, hi, hits, (delta < -1.e-12).sum(),
        (np.abs(delta) <= 1.e-12).sum(), (delta > 1.e-12).sum())
    extremes = []
    for count in (1, 2):
        deleted = [np.delete(delta, comb).mean()
                   for comb in itertools.combinations(range(12), count)]
        extremes.extend([min(deleted), max(deleted)])
    omitted.append([k, *extremes, np.delete(b['psd'] - b[k], 258, axis=0).mean()])
print('\nS7: reference, min/max after single date or two dates removed, shift excluding state 258')
for vals in omitted:
    row(*vals)
print('\nAll cross-checks passed.')
