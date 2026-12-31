"""Reproduce the geometry and ten-way roll summaries from compact records."""
from pathlib import Path
import geography as v
from math import isclose, sqrt
from collections import Counter
import csv
root = Path.cwd() / 'vector'


def load(p):
    rows = v.read(p)
    out = {v.ident(r): r for r in rows}
    assert len(rows) == len(out)
    return out


def stats(group):
    t = sum(float(x['common_s']) for x in group)
    matches = [x for x in group if x['joint'] == 'True']
    out = {'n': len(matches), 'seconds': t}
    for prefix in ('old_', 'new_'):
        def total(k): return sum(float(x[prefix + k]) for x in group)
        out[prefix + 'hours'] = sum(float(x[prefix + 's'])
                                    for x in matches) / 3600 if matches else None
        out[prefix + 'rms'] = sqrt(total('roll_sq_integral') / t)
        out[prefix + 'exposure'] = 100 * total('above_s') / t
    return out


def check(label):
    p = root / label
    q = root.parent / 'navigation' / label
    totals, table = v.check(p)
    old = load(q / 'missions.csv') | load(q / 'published.csv')
    new = load(p / 'missions.csv') | load(p / 'published.csv')
    flags = load(root.parent / 'navigation' / 'coastline_crosscheck.csv')
    geo = load(p / 'before_after.csv')
    ten = load(p / 'ten_way.csv')
    summary = {r['arm']: r for r in v.read(p / 'geometry.csv') if r['stratum'] == 'overall'}
    assert old.keys() == new.keys() == geo.keys()
    assert {k for k in old if k[-1] != 'published'} == ten.keys()
    for k, j in geo.items():
        a, b = old[k], new[k]
        published = k[-1] == 'published'
        assert (a['track_sha256'] == b['track_sha256']) == (j['same_track'] == 'True')
        assert int(j['old_flag']) == int(any(int(flags[k][f] or 0)
                                             for f in ('shore_intersecting_ways', 'breakwater_intersecting_ways')))
        assert (int(j['old_flag']) == 1) == (int(j['old_contacts']) > 0)
        for prefix, kind in [('new', 'fix'), ('native', 'native')]:
            assert int(j[prefix + '_contacts']) == int(b[kind + '_intersections'])
            assert int(j[prefix + '_flag']) == int(int(j[prefix + '_contacts']) > 0)
            assert isclose(float(j[prefix + '_min_m']), float(b[kind + '_min_m']), abs_tol=1e-8)
        pair = a['status'] == b['status'] == 'completed'
        joint = pair if published else a['joint_arrival'] == b['joint_arrival'] == 'True'
        assert pair == (j['pair'] == 'True') and joint == (j['joint'] == 'True')
        for side, data in [('old', a), ('new', b)]:
            assert float(j[side + '_s']) == float(data['duration_s'])
            assert j[side + '_status'] == data['status'] and j[side + '_hits'] == data['hits']
        if published:
            continue
        row = ten[k]
        t = min(float(x['common_s']) for x in (a, b))
        assert t == float(row['common_s']) and joint == (row['joint'] == 'True')
        for side, data in [('old', a), ('new', b)]:
            assert float(row[side + '_s']) == float(data['duration_s'])
            for col in ('roll_sq_integral', 'above_s'):
                val = float(row[side + '_' + col])
                ref = float(data['common_' + col])
                assert 0 <= val <= ref + 1e-7
                if t == float(data['common_s']):
                    assert isclose(val, ref, abs_tol=1e-8)
    print('Tracks with contacts at 5 s before / after and at 20 Hz after, minimum m, below 20 m')
    for arm in (*v.ARMS, 'published'):
        subset = [r for k, r in geo.items() if k[-1] == arm]
        entry = summary[arm]
        counts = [sum(int(r[col]) for r in subset)
                  for col in ('old_flag', 'new_flag', 'native_flag')]
        assert counts == [int(entry[k]) for k in ('old_flagged', 'fix_flagged', 'native_flagged')]
        low = sum(float(r['native_min_m']) < 20 for r in subset)
        clearance = min(float(r['native_min_m']) for r in subset)
        assert low == int(entry['below20_tracks']) and isclose(
            clearance, float(entry['native_min_m']))
        print(arm, counts, round(clearance, 4), low)
        if arm == 'published':
            continue
        agg = stats([x for k, x in ten.items() if k[-1] == arm])
        for prefix in ('old', 'new'):
            if agg['n']:
                assert isclose(agg[prefix + '_hours'] * 3600,
                               float(entry[prefix + '_joint_s']), abs_tol=1e-7)
        assert agg['n'] == int(entry['before_after_joint'])
        print('  before/after, common ten-way horizon', agg)
    finished = [r for r in geo.values() if r['joint'] == 'True' and r['arm'] != 'published']
    print(label, 'completed under both, tracks / old affected / new affected', len(finished),
          sum(int(q['old_flag']) for q in finished), sum(int(q['new_flag']) for q in finished))
    print(label, 'PH PSD delta above ten (s)', {r: sum(float(x['new_above_s']) - float(x['old_above_s']) for x in ten.values()
                                                       if x['arm'] == 'psd' and x['route'] == r) for r in sorted(set(q['route'] for q in ten.values()))})
    print(label, 'terminal records', dict(Counter(r['status'] for r in new.values())))
    return totals, table, summary, ten


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled.')
    for label in v.DAYS:
        check(label)
    print('PASS 150 fitted runs and 10 separate references, each matched to its original.')
