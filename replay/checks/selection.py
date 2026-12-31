"""Recompute the selection screen and voyage contrasts. No simulator or ML library required."""
import collections, csv, json, math, statistics
from pathlib import Path
HERE = Path.cwd() / 'harbor'
BASE = HERE.parent


def check_snapshot(a, b, key="root"):
    """Python 3.12 changed float summation. Keep counts and strings exact."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), key
        for k in a:
            check_snapshot(a[k], b[k], key + "." + k)
    elif isinstance(a, list):
        assert len(a) == len(b), key
        for i, v in enumerate(a):
            check_snapshot(v, b[i], key + "." + str(i))
    elif isinstance(a, float) and isinstance(b, float):
        assert math.isfinite(a) and math.isclose(a, b, abs_tol=1e-13, rel_tol=1e-13), (key, a, b)
    else:
        assert a == b, (key, a, b)


def csvrows(f):
    with open(f, encoding='utf-8-sig', newline='') as src:
        return list(csv.DictReader(src))


def rows(f):
    with open(f, encoding='utf-8') as src:
        return [json.loads(r) for r in src]


def limits():
    grids = collections.defaultdict(dict)
    for r in rows(BASE / 'paired-controls/actions.jsonl'):
        grids[r['panel'], r['state']][r['action']] = r['realized']
    assert len(grids) == 577 and all(len(g) == 9 for g in grids.values())
    choices = rows(BASE / 'paired-controls/choices.jsonl')
    assert len(choices) == 1369
    results = {}
    for arm in ['residual', 'psd', 'regression', 'physics', 'weakq', 'sigreg', 'asym']:
        bypanel = {}
        for q in choices:
            vals = grids[q['panel'], q['state']]
            bypanel.setdefault(q['panel'], []).append(vals[q[arm]] - min(vals.values()))
        results[arm] = {k: dict(n=len(v), hits=sum(x <= 1e-6 for x in v),
                                regret=statistics.mean(v)) for k, v in bypanel.items()}
    for arm, a, b in [('psd', 79, 782), ('residual', 79, 790), ('regression', 76, 783)]:
        x = {q['n']: q for q in results[arm].values()}
        assert x[108]['hits'] == a and x[1080]['hits'] == b
    reference = csvrows(BASE / 'screen.csv')
    assert len(reference) == 33 and all(
        not (int(x['original_hits']) >= 81 and int(x['december_hits']) >= 771) for x in reference)
    fits = {'residual': [float(r['roll_deg']) for r in csvrows(HERE / 'residual_roll.csv') if r['panel'] == 's5' and r['scope'] == 'all' and r['arm'] == 'residual'],
            'psd': [float(r['roll_deg']) for r in csvrows(BASE / 'forecasts.csv') if r['arm'] == 'psd' and r['seed'] in ('42', '43', '44')]}
    assert all(len(z) == 3 and max(z) <= 6.8 for z in fits.values())
    assert round(statistics.mean(fits['psd']), 3) == 5.625 and round(
        statistics.mean(fits['residual']), 3) == 5.664
    return dict(models=results, s5_by_fit=fits, screen_rows=len(reference), rows_passing_both=0)


def sailing():
    cases = csvrows(BASE / 'vector/historical/missions.csv') + \
        csvrows(BASE / 'vector/recent/missions.csv')
    assert len(cases) == 150
    arms = sorted(set(x['arm'] for x in cases))

    def key(x): return (x['day'], x['route'], x['seed'])
    cases_by_group = {key(x): {} for x in cases}
    for x in cases:
        cases_by_group[key(x)][x['arm']] = x
    assert len(cases_by_group) == 30 and all(len(z) == 5 for z in cases_by_group.values())
    for z in cases_by_group.values():
        assert len({x['status'] == 'completed' for x in z.values()}) == 1
        assert min(float(x['duration_s'])
                   for x in z.values()) == float(next(iter(z.values()))['common_s'])

    def summary(a):
        s = [x for x in cases if x['arm'] == a]
        t = sum(float(x['common_s']) for x in s)
        joint = [x for x in s if x['joint_arrival'] == 'True']
        assert len(joint) == 24 and sum(x['status'] == 'completed' for x in s) == 24
        return dict(n=len(s), arrivals=len(joint), targets=sum(int(x['targets']) for x in s), marks=sum(int(x['hits']) for x in s),
                    mean_h=statistics.mean(float(x['duration_s']) / 3600 for x in joint),
                    rms=math.sqrt(sum(float(x['common_roll_sq_integral']) for x in s) / t),
                    exposure_pct=100 * sum(float(x['common_above_s']) for x in s) / t,
                    gap_m=min(float(x['native_min_m']) for x in s),
                    below20=sum(float(x['native_min_m']) < 20 for x in s))
    stats = {a: summary(a) for a in arms}
    diffs = {k: (float(v['psd']['duration_s']) - float(v['residual']['duration_s'])) /
             3600 for k, v in cases_by_group.items() if v['psd']['joint_arrival'] == 'True'}
    blocks = sorted({k[:2] for k in diffs})
    assert len(blocks) == 8
    block_deltas = {
        day + ' ' + route: sum(v for k, v in diffs.items() if k[:2] == (day, route)) for day, route in blocks}
    wins = {}
    for day, route in [*blocks, ('all', 'all')]:
        times = {a: sum(float(v[a]['duration_s']) for k, v in cases_by_group.items() if k[:2] != (
            day, route) and v[a]['joint_arrival'] == 'True') / 3600 for a in arms}
        wins[day + ' ' + route] = dict(fastest=min(arms, key=times.get), fastest_no_global_infringement=min(
            (a for a in arms if stats[a]['below20'] == 0), key=times.get), hours=times)
    share = 100 * block_deltas['2026-12-28 costiera'] / sum(block_deltas.values())
    assert round(
        share, 1) == 93.6 and stats['residual']['marks'] == 186 and stats['psd']['marks'] == 162
    assert min(arms, key=lambda a: stats[a]['mean_h']) == 'residual'
    assert min(arms, key=lambda a: stats[a]['exposure_pct']) == 'psd'
    return dict(pooled=stats, time_share_pct=share, ph_minus_residual_hours=block_deltas, omissions=wins,
                psd_faster=sum(x < 0 for x in diffs.values()), residual_faster=sum(x > 0 for x in diffs.values()), ties=sum(x == 0 for x in diffs.values()))
