"""Recompute the identity-metric comparison. Python 3 and NumPy only.
Use --identity final/identity or --identity final/identity_fixed.
"""
from pathlib import Path
import numpy as np
import csv, json, argparse


def compare(base, root):
    data = np.load(base / 'commands.npz', allow_pickle=False)
    learned = np.load(base / 'v11.npz', allow_pickle=False)
    control = np.load(root / 'picks.npz', allow_pickle=False)
    out = {}
    for p, n in [('branches', 36), ('supplement', 360), ('coastal', 181)]:
        key = p + '_'
        a = learned[key + 'final']
        b = control[key + 'identity']
        assert a.shape == b.shape == (3, n)
        truth = data[key + 'realized_cost'].astype(float)
        assert np.isfinite(truth).all()
        ix = np.arange(n)
        l = truth[ix, a] - truth.min(1)
        q = truth[ix, b] - truth.min(1)
        mask = np.ones((3, n), bool)
        if p == 'coastal':
            mask = np.array([data[key + 'source_seed'] == s for s in (42, 43, 44)])
        diff = (l - q)[mask]
        rows = list(csv.DictReader((root / 'ranking.csv').open()))
        for arm, cost in (('learned', l), ('identity', q)):
            row, = [r for r in rows if r['panel'] == p and r['seed'] == 'all' and r['arm'] == arm]
            assert int(row['n']) == mask.sum() and int(row['hits']) == (cost[mask] <= 1.e-6).sum()
            assert abs(float(row['regret']) - cost[mask].mean()) < 1.e-12
        out[p] = dict(n=int(mask.sum()), changed=int((a[mask] != b[mask]).sum()),
                      improved=int((diff < 0).sum()), worsened=int((diff > 0).sum()), mean=float(diff.mean()))
        if p == 'supplement':
            x = (l - q).mean(0)
            days = np.array([str(t)[:10] for t in data[key + 'utc']])
            assert len(np.unique(days)) == 12
            daily = np.array([x[days == day].mean() for day in sorted(set(days))])
            rng = np.random.default_rng(20261228)
            ci = np.quantile(daily[rng.integers(0, 12, (20000, 12))].mean(1), [.025, .975])
            signs = 2 * ((np.arange(4096)[:, None] >> np.arange(12)) & 1) - 1
            signp = (abs((signs * daily).mean(1)) >= abs(daily.mean()) - 1e-14).mean()
            dates = [float(x[days != day].mean()) for day in sorted(set(days))]
            out[p].update(interval=ci.tolist(), omit_258=float(np.delete(x, 258).mean()),
                          omission_range=[min(dates), max(dates)], unadjusted_sign_p=float(signp),
                          by_seed=(l - q).mean(1).tolist(), by_day=dict(zip(sorted(set(days)), daily.tolist())))
    s5 = np.load(root / 'endpoints.npz', allow_pickle=False)
    rows = list(csv.DictReader((root / 's5.csv').open()))
    truth = s5['truth'].astype(float)
    i, j = s5['pairs'].T
    assert len(i) == 192 and len(truth) == 384
    metrics = []
    for s in (42, 43, 44):
        key = 'identity_psd_' + str(s) + '_'
        assert (s5[key + 'kappa'] == 1).all()
        residual = s5[key + 'mean'].astype(float) - truth

        def err(e): return [float(np.rad2deg(np.sqrt((e[:, 3]**2).mean()))),
                            float(32 * np.sqrt((e[:, :2]**2).sum(1).mean()))]
        metrics.append(err(residual) + err(residual[j] - residual[i]))
        t, = [r for r in rows if r['stage'] == 'psd' and r['day'] == 'all' and r['seed'] == str(s)]
        np.testing.assert_allclose([float(t[k]) for k in (
            'roll_deg', 'position_m', 'delta_roll_deg', 'delta_position_m')], metrics[-1], atol=1.e-12, rtol=0.)
    out['s5_mean'] = np.mean(metrics, axis=0).tolist()
    out['comparison'] = 'learned Q minus identity, J-PAR off for both. Negative is lower regret. December interval resamples 12 UTC dates with seed 20261228 and 20000 draws. Sign reversal p is descriptive and unadjusted.'
    return out


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--identity', type=Path, required=True)
    opts = args.parse_args()
    print(json.dumps(compare(Path.cwd(), opts.identity), indent=2, allow_nan=False))
