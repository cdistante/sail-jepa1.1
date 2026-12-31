"""Rebuild the paired J-PAR voyage outcomes from compact signed-roll intervals."""
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np

DATES = {'historical': ('2026-05-29', '2026-07-24'), 'recent': ('2026-12-28', '2026-12-29')}
GPX = {
    'costiera': ('084a19234126e2799b78824ad78ea7a51bd7172d77f14d8798d88c26d937a15e', 2, 86400),
    'Taranto': ('09bd304751ff300646d404a601bb072970124b0015debf1ca245451ba26f0563', 12, 205905),
    'Taranto2_003_014': ('36f94ee162c01b22937ad4de14cb9b918097abecc2047ebe0bb66b1501cc53a2', 11, 186745),
}
CASES = [(d, r, str(s)) for label, days in DATES.items() for d, r, s in product(days, GPX, (42, 43, 44))
         if label == 'historical' or r != 'Taranto2_003_014']
ARMS = ['off', 'on']
STOPS = ('completed', 'time_cap', 'controller_failure', 'guidance_failure',
         'weather_failure', 'shallow_water', 'vector_stop')
TABLES = ('missions', 'waypoints', 'paired', 'groups')
AXES = ('day', 'route', 'seed')


def digest(p):
    h = sha256()
    with Path(p).open('rb') as f:
        for buf in iter(lambda: f.read(1024 * 1024), b''): h.update(buf)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def route(path, r):
    assert digest(path) == GPX[r][0], path
    gps = ET.parse(path).findall('.//{*}rtept')
    names = [p.findtext('{*}name') for p in gps]
    assert len(gps) == GPX[r][1] + 1 and all(names)
    ll = np.array([[float(p.get(k)) for k in ('lat', 'lon')] for p in gps])
    return names, (ll - ll[0]) * 111320. * [1., np.cos(np.deg2rad(ll[0, 0]))]


def utc(day, secs):
    return (datetime.fromisoformat(day).replace(tzinfo=timezone.utc) + timedelta(seconds=float(secs))).isoformat().replace('+00:00', 'Z')


def pack_roll(y, ticks, common):
    # Existing control boundaries plus a possible partial common-window endpoint.
    cuts = np.union1d(ticks, [common]).astype(np.int32)
    assert cuts[0] == 0 and cuts[-1] == len(y) - 1 and np.all(np.diff(cuts) > 0)
    a, b = y[:-1], y[1:]

    def total(t): return np.add.reduceat(t, cuts[:-1])
    above_n = total((abs(b) > 10.).astype(np.int64)).astype(np.uint8)
    adjust = np.zeros_like(b)
    for sign in (-1, 1):
        inside_a = sign * a > 10.
        inside_b = sign * b > 10.
        k = inside_a != inside_b
        # A step may pass through both boundaries. Each contributes independently.
        adjust[k] += np.where(inside_a[k], 1., -1.) * (sign * 10. - a[k]) / (b[k] - a[k])
    peak = np.maximum.reduceat(abs(b), cuts[:-1])
    offset = np.zeros(len(peak), dtype=np.uint8)
    full = np.diff(cuts) == 100
    n = len(b) // 100
    if n:
        offset[full] = np.argmax(np.abs(b[:100 * n]).reshape(n, 100),
                                 axis=1)[cuts[:-1][full] // 100] + 1
    for j in np.flatnonzero(~full):
        offset[j] = np.argmax(abs(b[cuts[j]:cuts[j + 1]])) + 1
    np.testing.assert_array_equal(peak, abs(y[cuts[:-1] + offset]))
    return dict(cuts=cuts, roll_deg=y[cuts], right_sq=total(b * b), diff_sq=total((b - a)**2),
                peak_abs=peak, peak_offset=offset, above_n=above_n, cross_adjust=total(adjust))


def match(row, expected):
    for k, value in expected.items():
        raw = row[k]
        if value is None:
            ok = raw == ''
        elif isinstance(value, (bool, np.bool_, str)):
            ok = raw == str(value)
        elif isinstance(value, (int, np.integer)):
            ok = raw != '' and float(raw) == int(value)
        else:
            tol = 2.e-6 if k.endswith(('native_min_m', 'distance_m',
                                       'track_m', 'closest_fix_m')) else 1.e-7
            ok = raw != '' and math.isclose(float(raw), value, rel_tol=1.e-10, abs_tol=tol)
        assert ok, (row.get('day'), row.get('route'), row.get('seed'),
                    row.get('arm'), row.get('target'), k, raw, value)


def load_table(path, keys):
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    out = {tuple(row[k] for k in keys): row for row in rows}
    assert len(out) == len(rows)
    return out


def roll(t, start, end):
    cuts = t['cuts']
    i, j = np.searchsorted(cuts, [start, end])
    assert start == cuts[i] and end == cuts[j] and j > i
    b = slice(i, j)
    dt = (end - start) / 20.
    first, last = t['roll_deg'][[i, j]]
    sq = t['right_sq'][b].sum()
    energy = (sq + (first**2 - last**2) / 2. - t['diff_sq'][b].sum() / 6.) / 20.
    count = int(t['above_n'][b].sum())
    exposure = (count + t['cross_adjust'][b].sum()) / 20.
    peak_index = i + np.argmax(t['peak_abs'][b])
    peak = t['peak_abs'][peak_index]
    peak_t = cuts[peak_index] + int(t['peak_offset'][peak_index])
    if abs(first) >= peak:
        peak, peak_t = abs(first), start
    return dict(roll_rms_deg=math.sqrt(max(0, energy) / dt), peak_deg=peak, peak_time_s=(peak_t - start) / 20.,
                roll_sq_integral=energy, above_s=exposure, above_pct=100. * exposure / dt,
                sample_n=int(end - start), sample_above_n=count, sample_above_s=count / 20.,
                sample_above_pct=100. * count / (end - start), sample_rms_deg=math.sqrt(sq / (end - start)))


def validate_track(t, status, common):
    ticks = t['fix_ticks']
    count = len(ticks) - 1
    assert count > 0 and np.array_equal(ticks[:-1], 100 * np.arange(count))
    assert 0 < ticks[-1] - ticks[-2] <= 100
    if status not in ('shallow_water', 'vector_stop'):
        assert ticks[-1] == 100 * count
    assert t['ne_m'].shape == (count + 1, 2) and np.allclose(t['ne_m'][0], 0., atol=1e-6)
    for key in ('changed', 'switched', 'depth_m', 'gap_m'):
        assert t[key].shape == (count,)
    for key in ('changed', 'switched'):
        assert np.isin(t[key], (0, 1)).all()
    for a in t.values():
        assert np.isfinite(a).all()
    cuts = t['cuts']
    assert np.array_equal(cuts, np.union1d(ticks, [common]))
    lengths = np.diff(cuts)
    assert t['roll_deg'].shape == cuts.shape
    for key in ('right_sq', 'diff_sq', 'peak_abs', 'peak_offset', 'above_n', 'cross_adjust'):
        assert t[key].shape == lengths.shape
    assert ((t['peak_offset'] > 0) & (t['peak_offset'] <= lengths)).all()
    assert (t['above_n'] <= lengths).all()
    frac = t['above_n'] + t['cross_adjust']
    assert (frac >= -1.e-10).all() and (frac <= lengths + 1.e-10).all()
    assert (t['peak_abs'] >= abs(t['roll_deg'][1:])).all()
    assert (t['right_sq'] >= 0).all() and (t['diff_sq'] >= 0).all()


def mission(case, arm, t, record, gpx, common, paired, waypoints):
    day, r, seed = case
    names, points = gpx
    status = record['status']
    assert status in STOPS
    validate_track(t, status, common)
    ticks = t['fix_ticks']
    n = len(ticks) - 1
    dur = ticks[-1] / 20.
    assert dur <= GPX[r][2] and (status != 'time_cap' or dur == GPX[r][2])
    ne = t['ne_m']
    path = np.sqrt(np.sum(np.diff(ne, axis=0)**2, axis=1))
    available = n - int(status in ('shallow_water', 'vector_stop'))
    start = 0
    hits = 0
    blocked = False
    for target in range(1, len(names)):
        ref = waypoints.pop((*case, arm, str(target)))
        coords = ne[start + 1:] - points[target]
        distances = np.hypot(*coords.T)
        idx = np.flatnonzero(distances[:max(0, available - start)] <= 40.)
        found = bool(len(idx)) and not blocked
        end = start + 1 + int(idx[0]) if found else n
        stamp = ticks[end] / 20. if found else None
        row = dict(origin=names[target - 1], target=names[target], reached=found,
                   state='reached' if found else 'not_attempted' if blocked else 'interrupted',
                   elapsed_s=stamp, utc=utc(day, stamp) if found else None)
        if blocked:
            row.update({k: None for k in ('leg_s', 'distance_m', 'closest_fix_m', 'track_m', 'min_depth_m',
                                          'changes', 'switches', 'roll_rms_deg', 'peak_deg', 'peak_time_s', 'above_pct')})
            row.update(above_s=0., roll_sq_integral=0.)
        elif start == end:
            # A stop can follow the previous capture without another action.
            assert not found
            row.update(leg_s=0., distance_m=float(np.linalg.norm(ne[end] - points[target])),
                       closest_fix_m=None, track_m=0., min_depth_m=None, changes=0, switches=0,
                       roll_rms_deg=None, peak_deg=None, peak_time_s=None, above_pct=None,
                       above_s=0., roll_sq_integral=0.)
        else:
            assert end > start
            block = slice(start, end)
            z = roll(t, ticks[start], ticks[end])
            row.update({k: v for k, v in z.items() if not k.startswith('sample_')})
            row.update(leg_s=(ticks[end] - ticks[start]) / 20., distance_m=distances[end - start - 1],
                       closest_fix_m=distances[:end - start].min(), track_m=path[block].sum(),
                       min_depth_m=t['depth_m'][block].min(), changes=int(t['changed'][block].sum()),
                       switches=int(t['switched'][block].sum()))
        match(ref, row)
        hits += int(found)
        blocked = not found
        start = end
    done = hits == len(names) - 1
    assert start == n and done == (status == 'completed')
    full = roll(t, 0, ticks[-1])
    shared = roll(t, 0, common)
    result = dict(day=day, route=r, seed=seed, arm=arm, panel='historical' if day in DATES['historical'] else 'recent',
                  status=status, completed=done, hits=hits, targets=len(names) - 1, last_wp=names[hits] if hits else None,
                  duration_s=dur, end_utc=utc(day, dur), path_km=path.sum() / 1000., decisions=n,
                  joint_arrival=paired, arrival_s=dur if done else None, common_s=common / 20.,
                  trace_sha256=record['trace_sha256'], summary_sha256=record['summary_sha256'],
                  change=int(t['changed'].sum()), switches=int(t['switched'].sum()),
                  native_min_m=t['gap_m'].min(), min_depth_m=t['depth_m'].min(),
                  clearance_ok=t['gap_m'].min() >= 20., depth_ok=t['depth_m'].min() >= 3.,
                  native_below20_ticks=int(np.count_nonzero(t['gap_m'] < 20.)),
                  below_guard_ticks=int(np.count_nonzero(t['depth_m'] < 3.)), **full)
    result.update({'common_' + k: v for k, v in shared.items()})
    return result


def pair(a, b):
    joint = a['completed'] and b['completed']
    assert a['common_s'] == b['common_s'] == min(a['duration_s'], b['duration_s'])
    p = dict(joint_arrival=joint, common_s=a['common_s'], panel=a['panel'])
    for z in (a, b):
        for k in ('hits', 'targets', 'status', 'duration_s', 'arrival_s', 'roll_rms_deg', 'peak_deg', 'above_s',
                  'above_pct', 'common_roll_rms_deg', 'common_peak_deg', 'common_above_s', 'common_above_pct',
                  'common_sample_above_s', 'common_sample_above_pct', 'common_roll_sq_integral',
                  'native_min_m', 'min_depth_m', 'change', 'switches'):
            p[z['arm'] + '_' + k] = z[k]
    for k in ('hits', 'arrival_s', 'native_min_m', 'min_depth_m', 'common_roll_rms_deg', 'common_peak_deg',
              'common_above_s', 'common_above_pct', 'common_sample_above_s', 'common_sample_above_pct',
              'roll_rms_deg', 'peak_deg', 'above_s', 'above_pct'):
        skip = not joint and k in ('arrival_s', 'roll_rms_deg', 'peak_deg', 'above_s', 'above_pct')
        p['delta_' + k.replace('_pct', '_pp')] = None if skip else b[k] - a[k]
    p.update(delta_time_s=p['delta_arrival_s'],
             delta_time_pct=100 * p['delta_arrival_s'] / a['arrival_s'] if joint else None)
    return p


def group(rows):
    joint = [m for m in rows if m['joint_arrival']]
    arrived = [m for m in rows if m['completed']]
    out = dict(attempts=len(rows), completed=len(arrived), hits=sum(m['hits'] for m in rows),
               targets=sum(m['targets'] for m in rows), joint_n=len(joint),
               native_min_m=min(m['native_min_m'] for m in rows), min_depth_m=min(m['min_depth_m'] for m in rows),
               under20_missions=sum(not m['clearance_ok'] for m in rows), under3_missions=sum(not m['depth_ok'] for m in rows),
               below_guard_ticks=sum(m['below_guard_ticks'] for m in rows),
               below20_ticks=sum(m['native_below20_ticks'] for m in rows),
               decisions=sum(m['decisions'] for m in rows), changed=sum(m['change'] for m in rows))
    for status in STOPS[1:]:
        out[status] = sum(m['status'] == status for m in rows)
    for label, subset in [('joint', joint), ('common', rows), ('full', rows), ('arrivals', arrived)]:
        k = 'common_' if label == 'common' else ''
        duration = sum(m['common_s' if k else 'duration_s'] for m in subset)
        energy = sum(m[k + 'roll_sq_integral'] for m in subset)
        exposure = sum(m[k + 'above_s'] for m in subset)
        count = sum(m[k + 'sample_above_n'] for m in subset)
        peak = max((m[k + 'peak_deg'] for m in subset), default=None)
        stats = dict(n=len(subset), duration_s=duration, mean_s=duration / len(subset) if subset else None,
                     roll_sq_integral=energy, roll_rms_deg=math.sqrt(
                         energy / duration) if duration else None,
                     peak_deg=peak, above_s=exposure, above_pct=100 * exposure / duration if duration else None,
                     sample_above_s=count / 20., sample_above_pct=5 * count / duration if duration else None)
        out.update({label + '_' + key: v for key, v in stats.items()})
    out['common_s'] = out['common_duration_s']
    return out


def strata(rows):
    yield 'overall', 'all', rows
    for field in ('panel', 'day', 'seed', 'route'):
        levels = set(m[field] for m in rows)
        for level in sorted(levels):
            yield field, level, [m for m in rows if m[field] == level]
            if field != 'panel' and len(levels) > 1:
                yield 'omit_' + field, level, [m for m in rows if m[field] != level]
    for d, r in sorted({(m['day'], m['route']) for m in rows}):
        yield 'day_route', d + '/' + r, [m for m in rows if (m['day'], m['route']) == (d, r)]


def verify(compact, analysis, cases=CASES, rehearsal=False):
    meta = read(compact / 'manifest.json')
    assert meta['schema'] == 1 and meta['rehearsal'] == rehearsal
    for k in TABLES:
        assert digest(analysis / (k + '.csv')) == meta['analysis'][k], k
    data = {tuple(record[k] for k in (*AXES, 'arm')): record for record in meta['missions']}
    assert len(data) == len(meta['missions']) == 2 * len(cases)
    charts = {r: route(compact / (r + '.gpx'), r) for r in GPX}
    missions = load_table(analysis / 'missions.csv', (*AXES, 'arm'))
    pairs = load_table(analysis / 'paired.csv', AXES)
    waypoints = load_table(analysis / 'waypoints.csv', (*AXES, 'arm', 'order'))
    groups = load_table(analysis / 'groups.csv', ('stratum', 'level', 'arm'))
    sizes = list(map(len, [missions, pairs, waypoints, groups]))
    rows = []
    for case in cases:
        panel = []
        for arm in ARMS:
            rec = data.pop((*case, arm))
            assert rec['file'] == '_'.join((*case, arm)) + '.npz'
            f = compact / rec['file']
            assert digest(f) == rec['sha256']
            with np.load(f, allow_pickle=False) as npz:
                panel.append((dict(npz), rec))
        common = min(t['fix_ticks'][-1] for t, v in panel)
        joint = all(v['status'] == 'completed' for t, v in panel)
        result = []
        for arm, (t, rec) in zip(ARMS, panel, strict=True):
            m = mission(case, arm, t, rec, charts[case[1]], common, joint, waypoints)
            match(missions.pop((*case, arm)), m)
            result.append(m)
        match(pairs.pop(case), pair(*result))
        rows.extend(result)
    for arm in ARMS:
        for field, level, subset in strata([m for m in rows if m['arm'] == arm]):
            pooled = group(subset)
            match(groups.pop((field, level, arm)), pooled)
            if field == 'overall':
                print(arm, 'arrivals', pooled['completed'], 'waypoints', pooled['hits'], 'of', pooled['targets'],
                      'paired hours', round(pooled['joint_duration_s'] / 3600, 5),
                      'common roll RMS', round(pooled['common_roll_rms_deg'], 6),
                      'exposure s', round(pooled['common_above_s'], 6), flush=True)
    assert not any((data, missions, pairs, waypoints, groups))
    if not rehearsal:
        assert sizes[:3] == [60, 30, 468]
    size = sum(p.stat().st_size for p in compact.iterdir())
    print('PASS.', *sizes, 'mission, pair, waypoint and grouped rows verified respectively.',
          f'{size / 1.e6:.2f} MB', flush=True)
    return size


def sanity():
    # A crossing of both thresholds, a plateau at 10 and a common end in a block.
    y = np.array([-12., 12., 10., 10., 0., -15., -10., -10., 10., 11., 11.])
    t = pack_roll(y, np.array([0, len(y) - 1]), 3)
    v = roll(t, 0, len(y) - 1)
    assert math.isclose(v['above_s'], (2. / 12. + 1. + 1. / 3. + 1. + 1. + 1.) / 20.)
    assert math.isclose(roll(t, 0, 3)['above_s'], (2. / 12. + 1.) / 20.)
    assert v['peak_deg'] == 15. and v['peak_time_s'] == .25
    assert math.isclose(v['roll_sq_integral'], sum(
        (a * a + a * b + b * b) / 60 for a, b in zip(y, y[1:])))
    y = np.sin(np.arange(364)) * 15
    t = pack_roll(y, np.array([0, 100, 200, 300, 363]), 167)
    for a, b in [(0, 167), (0, 363), (100, 300), (200, 363)]:
        v = roll(t, a, b)
        assert v['peak_deg'] == abs(y[a:b + 1]).max()
        assert v['peak_time_s'] == np.argmax(abs(y[a:b + 1])) / 20
        assert math.isclose(v['roll_sq_integral'], sum(
            (l * l + l * r + r * r) / 60 for l, r in zip(y[a:b], y[a + 1:b + 1])))


if __name__ == "__main__":
    import zipfile
    import shutil

    sanity()
    # Read only the released summary tables and exact files used by the verifier.
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile("PH_PSD_JPAR_Navigation_Data.zip") as z:
        names = ["analysis/" + k + ".csv" for k in TABLES]
        names += ["compact/manifest.json"] + ["compact/" + r + ".gpx" for r in GPX]
        names += ["compact/" + "_".join((*case, arm)) + ".npz" for case in CASES for arm in ARMS]
        for name in names:
            out = Path(tmp) / name
            out.parent.mkdir(exist_ok=True)
            with z.open(name) as src, out.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        verify(Path(tmp) / "compact", Path(tmp) / "analysis")
