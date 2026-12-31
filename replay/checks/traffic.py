"""Recompute paired outcomes in the harbor and ferry sections. Use Python 3.9+."""
from pathlib import Path
import collections, csv, itertools, json, sys

HERE = Path.cwd() / 'harbor_extension'
H = HERE.parent / 'harbor'


def read(p):
    with open(p, encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def key(r):
    return r['id'], r['arm']


def yes(r, field='successful'):
    assert r[field] in ('True', 'False')
    return int(r[field] == 'True')


def basin():
    groups = collections.defaultdict(dict)
    rows = read(H / 'basin' / 'branches.csv')
    assert len(rows) == 336
    for r in rows:
        groups[r['id']][r['arm']] = yes(r)
    assert len(groups) == 42 and all(len(g) == 8 for g in groups.values())
    counts = collections.Counter(sum(g.values()) for g in groups.values())
    assert counts[0] == 30 and counts[8] == 9
    dates = sorted({r['day'] for r in rows})
    assert len(dates) == 3
    days = {r['id']: r['day'] for r in rows}
    pairs = {}
    for comp in ['physical', 'zc0', 'wq']:
        # Use integers in thirds to avoid comparing floating-point sums.
        def delta(g):
            ph = sum(g['ph' + s] for s in ('42', '43', '44'))
            other = 3 * g[comp] if comp != 'wq' else sum(g['wq' + s] for s in ('42', '43', '44'))
            return ph - other
        x = [sum(delta(g) for k, g in groups.items() if days[k] == d) for d in dates]
        signs = list(itertools.product((-1, 1), repeat=len(x)))
        p = sum(abs(sum(a * b for a, b in zip(z, x))) >= abs(sum(x)) for z in signs) / len(signs)
        assert p == 1.0
        pairs[comp] = {'date_deltas_in_thirds': x, 'two_sided_p': p}
    return dict(pairs=pairs, dates=dates, status=collections.Counter(r['status'] for r in rows),
                errors=collections.Counter(r['error'] for r in rows if r['error']),
                discordant={k: [a for a, s in g.items() if s] for k, g in groups.items() if 0 < sum(g.values()) < 8})


def traffic():
    old, cur = [{key(r): r for r in read(H / d / 'branches.csv')} for d in ['ferry', 'fairway']]
    assert len(old) == 24 and old.keys() == cur.keys()
    gain = collections.Counter(yes(cur[k]) - yes(old[k]) for k in cur)
    assert gain == {0: 19, 1: 5}
    assert {cur[k]['harbor'] for k in cur if yes(cur[k]) != yes(old[k])} == {'napoli'}
    flags = collections.Counter((r['harbor'], r['action']) for r in read(H / 'fairway' / 'traffic_reviews.csv')
                                if yes(r, 'projected_issue'))
    assert flags['napoli', 'unresolved'] == 26 and flags['napoli', 'contingency'] == 2
    rows = read(HERE / 'sensitivity.csv')
    assert len(rows) == 48
    summary = {}
    for policy in ('current', 'wait'):
        g = {key(r): r for r in rows if r['policy'] == policy}
        assert g.keys() == cur.keys()
        assert all(yes(r, 'complete_encounter') and yes(r, 'complete_follow_up')
                   for r in g.values())
        if policy == 'current':
            assert all(yes(r) == yes(cur[k]) and yes(r, 'ahead') ==
                       yes(cur[k], 'ahead') for k, r in g.items())
        counts = {k: sum(yes(r, k) for r in g.values()) for k in ('successful', 'clean_success', 'clean_astern',
                                                                  'release_held', 'ahead', 'abeam', 'astern_only')}
        counts['extended_astern'] = sum(r['extended_side'] == 'astern' for r in g.values())
        counts['marks'] = sum(int(r['reached']) for r in g.values())
        counts['minimum_gap_m'] = min(float(r['rectangle_min_lower_m']) for r in g.values())
        counts['timeout'] = [key(r) for r in g.values() if r['status'] == 'time_cap']
        assert counts['extended_astern'] == 16 and counts['clean_astern'] == 8
        summary[policy] = counts
    return dict(initial_to_keep_clear=gain, flagged_actions={str(k): v for k, v in flags.items()},
                sensitivity=summary)


if __name__ == "__main__":
    summary = json.dumps({"basin": basin(), "traffic": traffic()}, indent=2)
    assert json.loads(summary) == json.loads((HERE / "observed.json").read_text())
    print(summary)
