"""Recompute the aggregate S5 forecasts and paired contrasts from the saved 20 s endpoints."""
from pathlib import Path
import numpy as np, csv
p = Path.cwd() / 'final/probe'
z = np.load(p / 'endpoints.npz', allow_pickle=False)
left, right = z['pairs'].T
assert len(left) == 192 and len(z['truth']) == 384
assert np.array_equal(np.sort(np.r_[left, right]), np.arange(384))
fields = ['roll_deg', 'position_m', 'delta_roll_deg', 'delta_position_m']
with open(p / 's5.csv') as f:
    rows = list(csv.DictReader(f))
for stage in ['metric', 'psd']:
    for arm in ['base', 'historical']:
        actual = []
        for seed in [42, 43, 44]:
            e = z[f'{arm}_{stage}_{seed}_mean'].astype(float) - z['truth'].astype(float)
            err = [f for r in (e, e[right] - e[left]) for f in (np.rad2deg(np.sqrt(np.mean(r[:, 3]**2))),
                                                                32 * np.sqrt(np.mean(np.sum(r[:, :2]**2, axis=1))))]
            assert np.isfinite(e).all()
            row, = [r for r in rows if (r['arm'], r['stage'], r['seed'],
                                        r['day']) == (arm, stage, str(seed), 'all')]
            np.testing.assert_allclose(err, [float(row[k]) for k in fields], atol=1.e-6, rtol=0.)
            actual.append(err)
        print(stage, arm, 'mean of seed RMSE:', *np.mean(actual, axis=0))
