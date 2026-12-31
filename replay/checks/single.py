"""NumPy-only replay of matched single vs two-head outcomes.

Supply the evaluation directory, the manuscript commands.npz and v11.npz.
No training dependencies required. Files per seed are 42/raw_scores.npz, etc.
"""
import argparse, csv
import numpy as np
from pathlib import Path
from itertools import product


def screen(xy, raw):
    x, y = xy.T.astype(float)
    phi = np.column_stack([x, y, x * x, x * y, y * y])
    mod = np.column_stack([np.ones(9), phi])
    m = np.vstack([mod, [0., 0., 0., 0., 0., 2 * np.sqrt(.015)]])
    b = np.linalg.lstsq(m, np.r_[raw - raw.mean(), 0.], rcond=None)[0][1:]
    d, V = np.linalg.eigh([[2 * b[2], b[3]], [b[3], 2 * b[4]]])
    H = (V * d.clip(0))@V.T
    b[2:] = [H[0, 0] / 2, H[0, 1], H[1, 1] / 2]
    if np.std(phi@b - raw) > .020 or abs(b).max() < 1e-7:
        b[:] = 0.
    b = b / max(1., np.abs(b).sum() / .12)
    return phi@b


def main(folder, commands, v11):
    c = np.load(commands, allow_pickle=False)
    ref = np.load(v11, allow_pickle=False)
    picks = np.load(folder / 'picks.npz', allow_pickle=False)
    fits = [np.load(folder / str(s) / 'raw_scores.npz', allow_pickle=False) for s in (42, 43, 44)]
    for p in ('branches', 'supplement', 'coastal'):
        J = c[p + '_physical_cost'].astype(float)
        L = c[p + '_realized_cost'].astype(float)
        i = np.arange(len(J))
        G = L - L.min(1, keepdims=True)
        a, b = picks[p + '_off'], picks[p + '_single']
        np.testing.assert_array_equal(a, ref[p + '_final'])
        for h, z in enumerate(fits):
            pred = np.stack([screen(x, raw)
                             for x, raw in zip(c[p + '_coordinates'], z[p + '_raw'], strict=True)])
            np.testing.assert_allclose(pred, z[p + '_applied'], rtol=0., atol=2e-8)
            np.testing.assert_array_equal(np.argmin(J + pred, axis=1), b[h])
        keep = np.array([s == c[p + '_source_seed'] for s in (42, 43, 44)]
                        ) if p == 'coastal' else np.ones_like(a, dtype=bool)
        for tag, w in [('v1.1', a), ('single', b)]:
            v = G[i, w][keep]
            print(p, tag, 'n', len(v), 'hits', int((v <= 1e-6).sum()), 'regret', v.mean())
        delta = G[i, a] - G[i, b]
        tol = 1e-10
        print('v1.1 lower, tied, higher, total switches', int((delta[keep] < -tol).sum()), int(
            (abs(delta[keep]) <= tol).sum()), int((delta[keep] > tol).sum()), int((a[keep] != b[keep]).sum()))
        if p == 'supplement':
            days = np.array([str(t)[:10] for t in c[p + '_utc']])
            daily = np.array([delta[:, days == d].mean() for d in np.unique(days)])
            assert daily.shape == (12,)
            d = delta.mean()
            assert abs(d - daily.mean()) < 1.e-12
            idx = np.random.default_rng(20261228).integers(0, 12, (20000, 12))
            ci = np.quantile(daily[idx].mean(1), [.025, .975])
            perm = np.array(list(product((-1, 1), repeat=12)))
            prob = float(np.mean(abs(perm@daily / 12) >= abs(d) - 1.e-12))
            loo = (daily.sum() - daily) / 11
            print('v1.1 minus single', d, 'date CI', ci, 'raw sign-test p',
                  prob, 'date omission', loo.min(), loo.max())
            print('seed effects', delta.mean(1), 'omitting state 258', np.delete(delta, 258, 1).mean())
    z = np.load(folder / 'endpoints.npz', allow_pickle=False)
    left, right = z['pairs'].T
    for v in ['off', 'single']:
        err = []
        for s in (42, 43, 44):
            e = z[f'{v}_psd_{s}_mean'].astype(float) - z['truth'].astype(float)
            err.append([f for r in (e, e[right] - e[left])
                        for f in (np.rad2deg(np.sqrt(np.mean(r[:, 3]**2))), 32 * np.sqrt(np.mean(np.sum(r[:, :2]**2, axis=1))))])
        print(v, 'S5 mean roll, position, relative roll, relative position', np.mean(err, axis=0))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    for k in ('folder', 'commands', 'v11'):
        a.add_argument(k, type=Path)
    main(**vars(a.parse_args()))
