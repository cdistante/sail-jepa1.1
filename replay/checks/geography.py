"""Rebuild closed-loop counts, five-way time sums and matched roll from the compact release."""
from collections import defaultdict
from datetime import date
from pathlib import Path
from math import isclose, sqrt
from itertools import product
import sys
import csv

ARMS = ('psd', 'hamiltonian', 'residual', 'sigreg', 'v1')
NAMES = ('PH PSD + J-PAR', 'Ham-JEPA (marine)', 'WeakQ-Residual', 'SIGReg', 'SAIL-JEPA v1 refits')
ROUTES = {'costiera': 2, 'Taranto': 12, 'Taranto2_003_014': 11}
DAYS = {'historical': ['2026-05-29', '2026-07-24'], 'recent': ['2026-12-28', '2026-12-29']}
FITS = ['42', '43', '44']


def read(p):
    with p.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def ident(row):
    return tuple(row[k] for k in ('day', 'route', 'seed', 'arm'))


def number(row, field):
    return float(row[field])


def aggregate(rows):
    def total(k): return sum(float(x[k]) for x in rows)
    t = total('common_s')
    paired = [x for x in rows if x['joint_arrival'] == 'True']
    return dict(n=len(rows), arrivals=sum(x['status'] == 'completed' for x in rows),
                visits=int(total('hits')), targets=int(total('targets')),
                joint=len(paired), time=sum(float(x['duration_s']) for x in paired),
                rms=sqrt(total('common_roll_sq_integral') / t), pct=100 * total('common_above_s') / t,
                depth=min(float(x['min_depth_m']) for x in rows),
                active=int(total('active')), changed=int(total('change')), decisions=int(total('decisions')))


def check(p):
    routes = list(ROUTES)[:3 if p.name == 'historical' else 2]
    days = DAYS[p.name]
    ms, refs = read(p / 'missions.csv'), read(p / 'published.csv')
    keys = list(product(days, routes, FITS, ARMS))
    others = list(product(days, routes, [''], ['published']))
    rows = {ident(v): v for v in ms + refs}
    assert sorted(ident(v) for v in ms + refs) == sorted(keys + others)
    wps = defaultdict(list)
    for x in read(p / 'waypoints.csv') + read(p / 'published_waypoints.csv'):
        wps[ident(x)].append(x)
    assert wps.keys() == rows.keys()
    for key, x in rows.items():
        w = sorted(wps[key], key=lambda q: int(q['order']))
        m, hits = int(x['targets']), int(x['hits'])
        assert m == ROUTES[x['route']] == len(w)
        assert [int(q['order']) for q in w] == list(range(1, m + 1))
        assert [q['reached'] == 'True' for q in w] == [j < hits for j in range(m)]
        assert all(float(q['distance_m']) <= 40.000001 for q in w[:hits])
        times = [float(q['elapsed_s']) for q in w[:hits]]
        assert times == sorted(times) and all(t <= float(x['duration_s']) for t in times)
        assert (hits == m) == (x['status'] == 'completed')
        assert len(x['trace_sha256']) == 64
    for d, r, f in product(days, routes, FITS):
        block = [rows[(d, r, f, k)] for k in ARMS]
        cutoff = min(float(x['duration_s']) for x in block)
        joint = all(x['status'] == 'completed' for x in block)
        for x in block:
            assert float(x['common_s']) == cutoff and (x['joint_arrival'] == 'True') == joint
            assert isclose(float(x['common_roll_rms_deg'])**2 * cutoff,
                           float(x['common_roll_sq_integral']), abs_tol=1e-8)
            assert isclose(float(x['common_above_pct']) * cutoff / 100,
                           float(x['common_above_s']), abs_tol=1e-8)
    totals = {k: aggregate([x for x in ms if x['arm'] == k]) for k in ARMS}
    reported = {x['arm']: x for x in read(p / 'groups.csv') if x['stratum'] == 'overall'}
    for k, a in totals.items():
        for key, field in [('joint', 'joint_n'), ('time', 'joint_duration_s'), ('rms', 'common_roll_rms_deg'),
                           ('visits', 'hits'), ('arrivals', 'completed'), ('pct', 'common_above_pct')]:
            assert isclose(a[key], float(reported[k][field]), abs_tol=1e-8)
    print(p.name, '| arrivals, targets, n joint, sum h, RMS deg, >10 %, minimum depth m')
    for k, n in zip(ARMS, NAMES):
        a = totals[k]
        print(n, '%d/%d' % (a['arrivals'], a['n']), '%d/%d' % (a['visits'], a['targets']), a['joint'],
              '%.3f %.4f %.4f %.2f' % (a['time'] / 3600, a['rms'], a['pct'], a['depth']))
    print('Released v1, separate', sum(x['status'] == 'completed' for x in refs), 'of', len(refs))
    out = []
    for d, r in product(days, routes):
        all_fit = {arm: [rows[d, r, f, arm] for f in FITS] for arm in ARMS}
        a = [aggregate(all_fit[k]) for k in ARMS]
        out.append((date.fromisoformat(d).strftime('%d %b'), r, a))
        print(d, r, 'five-way finishes', a[0]['joint'], '| visits', [z['visits'] for z in a],
              '| mean joint h', [round(z['time'] / z['joint'] / 3600, 3) if z['joint'] else None for z in a])
    return totals, out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled.')
    root = Path.cwd() / 'navigation'
    for name in DAYS:
        check(root / name)


def map_sensitivity(root):
    coast = read(root / 'coastline_crosscheck.csv')
    assert len(set(map(ident, coast))) == len(coast) == 160
    geo = {ident(r): (int(r['shore_intersecting_ways'] or '0') > 0,
                      int(r['breakwater_intersecting_ways'] or '0') > 0) for r in coast}
    for panel in DAYS:
        rows = read(root / panel / 'missions.csv')
        refs = read(root / panel / 'published.csv')
        flagged = {ident(r)[:3] for r in rows if any(geo[ident(r)])}
        kept = [r for r in rows if ident(r)[:3] not in flagged and r['joint_arrival'] == 'True']
        assert len(kept) == 45
        print(panel, '| flag counts shore/breakwater/union, matched hours, RMS, exposure on unflagged groups')
        for k in (*ARMS, 'published'):
            subset = [r for r in rows + refs if r['arm'] == k]
            flags = [geo[ident(r)] for r in subset]
            totals = [sum(q[0] for q in flags), sum(q[1] for q in flags), sum(map(any, flags))]
            if k == 'published':
                print(k, totals)
                continue
            val = aggregate([r for r in kept if r['arm'] == k])
            print(k, totals, val['time'], val['time'] / 3600, val['rms'], val['pct'])
    assert sum(map(any, geo.values())) == 58


if __name__ == '__main__':
    map_sensitivity(root)
