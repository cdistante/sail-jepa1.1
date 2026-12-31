"""Numerical replay checks for the eight controllers. No external files or optimizer."""
import csv, json, statistics, math, sys
from pathlib import Path
import numpy as np
from selection import limits, sailing, check_snapshot
ROOT = Path.cwd() / 'harbor'
ARMS = ['physical', 'zc0', 'ph42', 'ph43', 'ph44', 'wq42', 'wq43', 'wq44']
CONFIG = {'Physical': ARMS[:1], 'Zero': ARMS[1:2], 'PH PSD': ARMS[2:5], 'WeakQ-Residual': ARMS[5:]}


def read(f):
    with open(f, encoding='utf-8-sig', newline='') as s:
        return list(csv.DictReader(s))


def yes(b):
    assert b in ['True', 'False'], repr(b)
    return b == 'True'


def edges(size):
    return np.array([1, -1, -1, 1]) * size[0] / 2 + 1j * np.array([1, 1, -1, -1]) * size[1] / 2


def rect_box(corners, size):
    return np.hypot(np.maximum(abs(corners.real) - size[0] / 2, 0), np.maximum(abs(corners.imag) - size[1] / 2, 0)).min(axis=1)


def separation(z, arm):
    # Re-evaluate the distance of each hull's four vertices to the other rectangle.
    # A separating axis is required for every pose used by this diagnostic.
    p = z[arm + '_pos'] - z['ferry']
    d = z['ferry'][1] - z['ferry'][0]
    bearing = np.arctan2(d[1], d[0])
    yaw = z[arm + '_yaw'] - bearing
    center = (p[:, 0] + 1j * p[:, 1]) * np.exp(-1j * bearing)
    own, ferry = z['own_size_m'], z['ferry_size_m']
    a = center[:, None] + edges(own) * np.exp(1j * yaw[:, None])
    b = (edges(ferry) - center[:, None]) * np.exp(-1j * yaw[:, None])
    separate = np.zeros(len(yaw), bool)
    for vertex, box in [(a, ferry), (b, own)]:
        for i, col in enumerate((vertex.real, vertex.imag)):
            separate |= (col.min(axis=1) > box[i] / 2) | (col.max(axis=1) < -box[i] / 2)
    gap = np.minimum(rect_box(a, ferry), rect_box(b, own))
    gap[~separate] = 0.
    np.testing.assert_allclose(z[arm + '_gap'], gap, atol=1.e-7, rtol=0.)
    # Interpolate centerline crossings, retaining the longitudinal position.
    lateral = center.imag
    ids = np.flatnonzero(lateral[:-1] * lateral[1:] < 0.)
    alpha = lateral[ids] / (lateral[ids] - lateral[ids + 1])
    longitudinal = (1 - alpha) * center.real[ids] + alpha * center.real[ids + 1]
    return gap, longitudinal


def verify(d):
    src = ROOT / d
    data = read(src / 'branches.csv')
    ids = sorted({r['id'] for r in data})
    assert len(ids) == (42 if d == 'basin' else 3)
    assert len(data) == 8 * len(ids)
    marks = read(src / ('marks.csv' if d == 'fairway' else 'visits.csv'))
    cross = read(src / ('crossings.csv' if d == 'fairway' else 'gate_events.csv'))
    summary = {}
    groups = {i: {r['arm']: r for r in data if r['id'] == i} for i in ids}
    with np.load(src / 'matched_roll.npz', allow_pickle=False) as chunks:
        for key, z in groups.items():
            assert set(z) == set(ARMS)
            duration = min(float(v['full_seconds']) for v in z.values())
            joint = all(yes(v['successful']) for v in z.values())
            for arm, r in z.items():
                assert abs(float(r['matched_seconds']) - duration) < 1.e-6
                assert yes(r['joint']) == joint
                sel = lambda items: [x for x in items if x['id'] == key and x['arm'] == arm]
                order = sel(marks)
                hits = [x for x in order if yes(x['captured'])]
                assert len(order) == int(r['marks']) and len(hits) == int(r['reached'])
                assert [int(x['index']) for x in hits] == list(range(1, len(hits) + 1))
                assert all(float(x['range_m']) <= 40 + 1.e-6 for x in hits)
                assert all(float(y['t_s']) > float(x['t_s']) for x, y in zip(hits, hits[1:]))
                gate = sorted(sel(cross), key=lambda x: float(x['t_s']))
                assert bool(gate and yes(gate[-1]['correct'])) == yes(r['latest_correct'])
                safe = len(hits) == len(order) and bool(gate and yes(gate[-1]['correct'])) and not int(
                    r['intersections']) and float(r['min_gap_m']) >= 20. and float(r['swept_depth_m']) >= 3.
                assert safe == yes(r['safe_arrived'])
                chk = chunks[key + '__' + arm]
                if duration:
                    np.testing.assert_allclose(chk[:, :3].sum(0), [duration, float(
                        r['matched_roll_sq_integral']), float(r['matched_above_s'])], rtol=1.e-9, atol=1.e-7)
                    assert abs(chk[:, 3].max() - float(r['matched_peak_deg'])) < 1.e-7
                if d != 'basin':
                    safe = safe and yes(r['complete_encounter']) and float(
                        r['rectangle_min_lower_m']) >= 20.
                assert safe == yes(r['successful'])
            if d == 'basin':
                continue
            with np.load(ROOT / (d + '_' + key.split('_')[0] + '.npz'), allow_pickle=False) as tr:
                vel = np.diff(tr['ferry'], axis=0) * 20
                np.testing.assert_allclose(vel, np.tile(vel[0], (len(vel), 1)), atol=1.e-9)
                assert abs(np.linalg.norm(vel[0]) - 3.) < 1.e-8 and len(vel) == 4600
                for arm, r in z.items():
                    np.testing.assert_allclose(tr['physical_pos'][0],
                                               tr[arm + '_pos'][0], atol=1.e-9, rtol=0.)
                    gap, lons = separation(tr, arm)
                    assert 0 <= gap.min() - float(r['rectangle_min_lower_m']) < .005
                    assert (gap.min() >= 20.) == yes(r['rectangle_meets20'])
                    if d == 'fairway':
                        assert bool((lons > 0).any()) == yes(r['ahead'])
                        flags = tr[arm + '_issue']
                        assert int(sum(flags)) == int(r['projected_issues'])
                        assert yes(r['clean_success']) == (yes(r['successful']) and not yes(
                            r['ahead']) and yes(r['disengaged']) and not flags.any())

    def aggregate(arms, selected=ids):
        records = [groups[k][a] for k in selected for a in arms]

        def ss(field): return sum(float(r[field]) for r in records)

        def count(field): return sum(yes(r[field]) for r in records)
        n = len(arms)
        denom = ss('matched_seconds')
        joint = [k for k in selected if all(yes(q['successful']) for q in groups[k].values())]
        byfit = [sum(float(groups[k][a]['full_seconds']) for k in joint) for a in arms]
        out = dict(n=len(records), joint=len(joint), reached=int(ss('reached')), marks=int(ss('marks')), success=count('successful'),
                   valid=count('valid_arrived'), gate=count('latest_correct'), intersections=int(ss('intersections')),
                   arrivals_by_fit=[sum(yes(groups[k][a]['successful'])
                                        for k in selected) for a in arms],
                   all_fits=sum(all(yes(groups[k][a]['successful'])
                                    for a in arms) for k in selected),
                   any_fit=sum(any(yes(groups[k][a]['successful'])
                                   for a in arms) for k in selected),
                   total_by_fit_s=byfit, mean_joint_sum_s=statistics.mean(byfit) if joint else None, matched_s=denom / n,
                   rms_deg=math.sqrt(ss('matched_roll_sq_integral') / denom) if denom else None,
                   peak_deg=max([float(q['matched_peak_deg'] or 0.) for q in records]),
                   mean_above_s=ss('matched_above_s') / n, above_pct=100 * ss('matched_above_s') / denom if denom else None,
                   min_coast_m=min(float(r['min_gap_m']) for r in records), min_depth_m=min(float(r['swept_depth_m']) for r in records),
                   on_ticks=int(ss('neural_on_ticks')), ticks=int(ss('ticks')))
        if d != 'basin':
            out.update(hull_gap_m=min(float(q['rectangle_min_lower_m']) for q in records),
                       clearance_only=count('rectangle_meets20'), point_only=count('advisory_met'), hull_below_s=ss('rectangle_below20_lower_s'))
        if d == 'fairway':
            out.update(clean=count('clean_success'), ahead=count('ahead'), disengaged=count('disengaged'), issues=int(ss('projected_issues')),
                       issue_cases=sum(int(r['projected_issues']) > 0 for r in records),
                       geometry=sum(yes(r['successful']) and yes(r['disengaged']) and not yes(r['ahead']) for r in records))
        return out
    summary['group'] = {k: aggregate(v) for k, v in CONFIG.items()}
    summary['arm'] = {a: aggregate([a]) for a in ARMS}
    summary['harbor'] = {h: {k: aggregate(v, [i for i in ids if i.split(
        '_')[0] == h]) for k, v in CONFIG.items()} for h in sorted({i.split('_')[0] for i in ids})}
    if d == 'basin':
        for direction in ('inbound', 'outbound'):
            summary[direction] = {k: aggregate(
                v, [i for i in ids if i.endswith(direction)]) for k, v in CONFIG.items()}
        summary['leave_out'] = {h: {k: aggregate(v, [i for i in ids if i.split(
            '_')[0] != h]) for k, v in CONFIG.items()} for h in summary['harbor']}
    return summary


if __name__ == '__main__':
    assert __debug__
    limits()
    sailing()
    for study in ['basin', 'ferry', 'fairway']:
        summary = verify(study)
        f = ROOT / study / 'verified.json'
        check_snapshot(summary, json.loads(f.read_text()))
        print('PASS', study)
        for key, r in summary['group'].items():
            print(key, 'success', r['success'], '/', r['n'], 'marks', r['reached'], '/',
                  r['marks'], 'time', r['mean_joint_sum_s'], 'RMS', round(r['rms_deg'], 4))
