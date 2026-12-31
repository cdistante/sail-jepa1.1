"""Recheck the comparison across six selectors from the stored roll integrals."""
from pathlib import Path
import math, csv
from collections import defaultdict
root = Path.cwd()


def read(p):
    with open(p) as inp:
        return list(csv.DictReader(inp))


arms = ['off', 'psd', 'v1', 'sigreg', 'residual', 'hamiltonian']
rows = read(root / 'aligned_moments.csv')
groups = defaultdict(list)
for r in rows:
    groups[r['day'], r['route'], r['seed']].append(r)
assert len(groups) == 30 and len(rows) == 180
for group in groups.values():
    assert sorted(r['arm'] for r in group) == sorted(arms)
    assert len({r['targets'] for r in group}) == 1
    assert {float(r['common_s']) for r in group} == {min(float(r['duration_s']) for r in group)}
    for r in group:
        r['joint'] = all(v['status'] == 'completed' for v in group)
        assert int(r['hits']) <= int(r['targets'])
        assert (r['hits'] == r['targets']) == (r['status'] == 'completed')
        assert float(r['min_depth_m']) >= 3 and int(r['native_intersections']) == 0
        assert float(r['above_s']) <= float(r['common_s'])
        assert abs(float(r['roll_rms_deg'])**2 * float(r['common_s']) -
                   float(r['roll_sq_integral'])) < 1.e-6
out = []
for period in ('MayJuly', 'December', 'All'):
    for arm in arms:
        subset = [r for r in rows if r['arm'] == arm and (
            period == 'All' or (r['day'][5:7] == '12') == (period == 'December'))]
        joint = [r for r in subset if r['joint']]

        def total(k): return sum(float(r[k]) for r in subset)
        row = dict(period=period, arm=arm, n=len(subset), arrived=sum(r['status'] == 'completed' for r in subset), hits=int(total('hits')), targets=int(total('targets')), joint=len(joint), hours=sum(float(
            r['duration_s']) for r in joint) / 3600, common_h=total('common_s') / 3600, rms=math.sqrt(total('roll_sq_integral') / total('common_s')), exposure_pct=100 * total('above_s') / total('common_s'), clearance=min(float(r['native_min_m']) for r in subset))
        out.append(row)
        print(period, arm, *[round(x, 5) for x in list(row.values())[2:]])
expected = read(root / 'aligned_summary.csv')
assert len(out) == len(expected)
for x, y in zip(out, expected):
    assert all(str(x[k]) == y[k] or abs(float(x[k]) - float(y[k])) < 1e-9 for k in x)
print('All six-way alignments and summary rows agree.')
