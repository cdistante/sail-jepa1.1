"""Statewise coefficient feasibility diagnostic for the historical three-fit archive.

The read-only replay checks stored vectors with NumPy.
"""
from pathlib import Path
import argparse, csv, io, hashlib, json
import numpy as np

B = .12
CERT = 1.e-8
SOLVER_TOL = 1.e-9
ARCHIVE = Path('commands.npz')
OUT = Path('manuscript_bound')
PANELS = ['branches', 'supplement', 'coastal']
# Every K row gives a necessary linear inequality K beta <= 0.
DIAG = -np.eye(5)[[2, 4]]


def directions(n):
    angle = np.arange(n) * 2 * np.pi / n
    co, si = np.cos(angle), np.sin(angle)
    # For H=[2 beta3, beta4; beta4, 2 beta5], the eigenvalues are
    # t +/- norm((beta3 - beta5, beta4)), where t=beta3+beta5.
    return np.column_stack((np.zeros((n, 2)), co - 1, si, -co - 1))


def screen(phi, v):
    # Rebuild the centered fit using the actual augmented least-squares system.
    g = np.column_stack((np.ones(9), phi))
    design = np.vstack((g, [0., 0., 0., 0., 0., 2 * np.sqrt(.015)]))
    beta = np.linalg.lstsq(design, np.r_[v - v.mean(), 0.], rcond=None)[0][1:]
    eig, q = np.linalg.eigh([[2 * beta[2], beta[3]], [beta[3], 2 * beta[4]]])
    H = (q * np.clip(eig, 0, None))@q.T
    beta[2:] = [H[0, 0] / 2, H[0, 1], H[1, 1] / 2]
    error = np.std(phi@beta - v)
    if error > .020 or abs(beta).max() < 1.e-7:
        beta[:] = 0.
    beta /= max(1., np.abs(beta).sum() / B)
    return beta, error


def lp(D, g, K):
    """Maximize a simultaneous winning margin, then construct an independent upper bound."""
    from scipy.optimize import linprog
    n = len(g)
    W = np.vstack((D, K, np.zeros(5)))
    rows = np.column_stack((W, -W, np.r_[np.ones(n), np.zeros(len(K) + 1)]))
    rows[-1, :10] = 1.
    res = linprog(np.r_[np.zeros(10), -1.], rows, np.r_[g, np.zeros(len(K)), B],
                  bounds=[(0, None)] * 10 + [(None, None)], method='highs',
                  options={'primal_feasibility_tolerance': SOLVER_TOL, 'dual_feasibility_tolerance': SOLVER_TOL})
    if not res.success:
        raise RuntimeError(res.message)
    w = np.maximum(0., -res.ineqlin.marginals[:-1])
    assert np.isfinite(w).all() and w[:n].sum() > 0.
    w /= w[:n].sum()
    upper = float(g@w[:n] + B * np.max(abs(W[:-1].T@w)))
    assert upper >= -res.fun - 1e-7
    return upper, res.x[:5] - res.x[5:10], w


def solve(phi, J, i, idx, R):
    rivals = idx[idx != i]
    D = phi[i] - phi[rivals]
    g = J[rivals] - J[i]
    pair = float(min(g + B * np.max(abs(D), axis=1)))
    row = dict(pair=pair, diagonal=pair, outer=pair, witness=-np.inf, fit_error=np.nan, n=0)
    if pair < -CERT:
        w = np.zeros(len(g) + len(DIAG))
        w[int(np.argmin(g + B * np.max(abs(D), axis=1)))] = 1.
        return dict(row, kind='exclude', vector=w.tolist())
    if min(g) > CERT:
        # A zero correction is a valid, screened-out head.
        row.update(witness=float(min(g)), fit_error=0.)
        return dict(row, kind='retain', vector=np.zeros(9).tolist())
    for n in (0, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        K = DIAG if n == 0 else np.vstack((DIAG, directions(n)))
        upper, beta, w = lp(D, g, K)
        if n == 0:
            row['diagonal'] = min(upper, pair)
        row.update(outer=min(row['outer'], upper), n=n)
        if row['outer'] < -CERT:
            assert upper < -CERT
            return dict(row, kind='exclude', vector=w.tolist())
        # Construct a PSD point from the relaxed solution. The witness is
        # accepted only if the actual screening procedure selects i strictly.
        raw = phi@beta + R * beta[4]
        applied, err = screen(phi, raw)
        gap = float(min(g - D@applied))
        assert np.linalg.norm(applied, 1) <= B + 1e-12
        if gap > row['witness']:
            row.update(witness=gap, fit_error=float(err))
        if gap > CERT:
            assert gap <= row['outer'] + 1e-7
            return dict(row, kind='retain', vector=raw.tolist())
    raise ArithmeticError('No verified strict witness or upper certificate')


def run(path):
    out = []
    summary = []
    checks = []
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as archive:
        for panel in PANELS:
            d = {k[len(panel) + 1:]: archive[k] for k in archive.files if k.startswith(panel + '_')}
            x, y = d['coordinates'].transpose(2, 0, 1)
            P = np.stack((x, y, x * x, x * y, y * y), axis=-1)
            for s, phi in enumerate(P):
                J = d['physical_cost'][s]
                L = d['realized_cost'][s]
                rud = d['commands'][s, :, 0]
                same = rud[:, None] == rud[None, :]
                assert np.all(same.sum(1) == 3)
                # With X centered, X'R=.06 e5 offsets the curvature penalty.
                X = phi - phi.mean(axis=0)
                R = X@np.linalg.solve(X.T@X, [0., 0., 0., 0., .06])
                assert np.max(abs(X.T@R - [0., 0., 0., 0., .06])) < 1e-10
                stage = []
                for name in ('rudder', 'flap'):
                    results = []
                    for i in range(9):
                        ids = np.arange(9) if name == 'rudder' else np.flatnonzero(same[i])
                        q = solve(phi, J, i, ids, R)
                        checks.append(dict(panel=panel, state=int(
                            d['index'][s]), stage=name, command=i, **q))
                        results.append(q)
                    stage.append(results)
                for mode in ('pair', 'diagonal', 'outer', 'witness'):
                    mask = []
                    for vals in stage:
                        mask.append(np.array([z[mode] > CERT if mode ==
                                              'witness' else z[mode] >= -CERT for z in vals]))
                    first, second = mask
                    final = (same & first[None, :]).any(axis=1) & second
                    if mode != 'witness':
                        assert final[d['psd'][:, s]].all()
                    if mode == 'pair':
                        pair = final
                    if mode == 'diagonal':
                        assert np.all(~final | pair)
                        diagonal = final
                    if mode == 'outer':
                        assert np.all(~final | diagonal)
                        outer = final
                    if mode == 'witness':
                        assert np.all(~final | outer)
                    assert final.any()
                    out.append(dict(panel=panel, state=d['index'][s], mode=mode, retained=int(final.sum()),
                                    bitmask=sum((1 << j)for j, k in enumerate(final) if k),
                                    floor=float(L[final].min() - L.min())))
            for mode in ('pair', 'diagonal', 'outer', 'witness'):
                vals = [v for v in out if v['panel'] == panel and v['mode'] == mode]
                summary.append(dict(panel=panel, mode=mode, states=len(vals), retained=sum(v['retained'] for v in vals),
                                    excluded=sum(v['floor'] > 1.e-6 for v in vals), mean=float(np.mean([v['floor'] for v in vals]))))
    return dict(sha256=sha, summary=summary, states=out, checks=checks)


def validate(path, proofs):
    """Replay stored outputs or dual upper certificates from scratch, without solving."""
    checks = {(r['panel'], r['state'], r['stage'], r['command']): r for r in proofs}
    assert len(proofs) == len(checks) == 577 * 18
    final = {}
    margins = []
    uppers = []
    errors = []
    total = 0
    with np.load(path, allow_pickle=False) as archive:
        for panel in PANELS:
            d = {k[len(panel) + 1:]: archive[k] for k in archive.files if k.startswith(panel + '_')}
            for s, k in enumerate(d['index']):
                x, y = d['coordinates'][s].T
                phi = np.stack((x, y, x * x, x * y, y * y), axis=1)
                J = d['physical_cost'][s]
                rud = d['commands'][s, :, 0]
                same = rud[:, None] == rud[None, :]
                ok = np.zeros((2, 9), dtype=bool)
                for step, name in enumerate(('rudder', 'flap')):
                    for i in range(9):
                        a = checks[panel, int(k), name, i]
                        z = np.array(a['vector'], dtype=float)
                        assert np.isfinite(z).all()
                        rivals = np.flatnonzero((np.arange(9) != i) & (
                            True if step == 0 else same[i]))
                        m = len(rivals)
                        total += 1
                        if a['kind'] == 'retain':
                            assert z.shape == (9,)
                            coef, err = screen(phi, z)
                            H = np.array([[2 * coef[2], coef[3]], [coef[3], 2 * coef[4]]])
                            assert np.linalg.norm(coef, 1) <= B + 1e-12
                            assert np.linalg.eigvalsh(H).min() >= -1.e-12
                            val = J + phi@coef
                            margin = float(np.min(val[rivals]) - val[i])
                            assert margin > CERT
                            margins.append(margin)
                            errors.append(float(err))
                            ok[step, i] = True
                        else:
                            assert a['kind'] == 'exclude'
                            # Only the diagonal and four axis projections are needed.
                            # Redundant diagonal rows are retained in the saved dual.
                            K = DIAG if a['n'] == 0 else np.vstack((DIAG, directions(a['n'])))
                            lam = z[:m]
                            mu = z[m:]
                            assert np.min(z) >= 0 and abs(
                                lam.sum() - 1.) < 1e-12 and len(mu) == len(K)
                            lam = lam / lam.sum()
                            g = J[rivals] - J[i]
                            D = phi[i] - phi[rivals]
                            bound = float(lam@g + B * np.linalg.norm(lam@D + mu@K, ord=np.inf))
                            assert bound < -CERT
                            uppers.append(bound)
                feasible = ok[1] & (same & ok[0][None, :]).any(axis=1)
                assert feasible.any() and feasible[d['psd'][:, s]].all()
                final[panel, int(k)] = sum(1 << j for j in np.flatnonzero(feasible))
    assert total == len(checks)
    return final, dict(verified_stages=total, retained=len(margins), excluded=len(uppers),
                       minimum_verified_winning_margin=min(margins), maximum_exclusion_upper_bound=max(uppers),
                       maximum_refit_error=max(errors))


def csv_text(rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=rows[0].keys(), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return s.getvalue()


def output(path, folder, check):
    import gzip
    certificate = folder / 'stage_certificates.jsonl.gz'
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
        v = run(path)
        keys = ['panel', 'state', 'stage', 'command', 'n', 'kind', 'vector']
        records = [{k: r[k] for k in keys} for r in v['checks']]
        certificate.write_bytes(gzip.compress(''.join(json.dumps(z, separators=(
            ',', ':'), allow_nan=False) + '\n' for z in records).encode(), mtime=0))
        (folder / 'sets.csv').write_text(csv_text(v['states']))
        (folder / 'summary.csv').write_text(csv_text(v['summary']))
    with gzip.open(certificate, 'rt')as f:
        proofs = [json.loads(line)for line in f]
    final, stats = validate(path, proofs)
    stats['sha256_commands'] = hashlib.sha256(path.read_bytes()).hexdigest()
    stats['sha256_certificates'] = hashlib.sha256(certificate.read_bytes()).hexdigest()
    with (folder / 'sets.csv').open()as f:
        sets = list(csv.DictReader(f))
    with (folder / 'summary.csv').open()as f:
        groups = list(csv.DictReader(f))
    assert len(sets) == 577 * 4 and len(groups) == len(PANELS) * 4
    with np.load(path, allow_pickle=False)as a:
        for panel in PANELS:
            d = {k[len(panel) + 1:]: a[k] for k in a.files if k.startswith(panel + '_')}
            for tag in ('pair', 'diagonal', 'outer', 'witness'):
                vals = [r for r in sets if r['panel'] == panel and r['mode'] == tag]
                assert len(vals) == len(d['index'])
                for s, r in enumerate(vals):
                    state = int(d['index'][s])
                    assert state == int(r['state'])
                    if tag == 'pair':
                        x, y = d['coordinates'][s].T
                        phi = np.column_stack([x, y, x * x, x * y, y * y])
                        j = d['physical_cost'][s]
                        c = j[:, None] - j <= B * abs(phi[:, None] - phi[None, :]).max(2) + 1e-10
                        rud = d['commands'][s, :, 0]
                        same = rud[:, None] == rud
                        ok = (same & c.all(1)[None, :]).any(1) & (~same | c).all(1)
                        assert sum(1 << i for i in np.flatnonzero(ok)) == int(r['bitmask'])
                    if tag in ('witness', 'outer'):
                        assert int(r['bitmask']) == final[panel, state]
                    selected = np.array([bool(int(r['bitmask']) & (1 << i))for i in range(9)])
                    assert selected.sum() == int(r['retained'])
                    L = d['realized_cost'][s]
                    assert abs(L[selected].min() - L.min() - float(r['floor'])) <= 1.e-12
                g = next(r for r in groups if r['panel'] == panel and r['mode'] == tag)
                assert int(g['states']) == len(vals)
                assert int(g['retained']) == sum(int(r['retained']) for r in vals)
                assert int(g['excluded']) == sum(float(r['floor']) > 1e-6 for r in vals)
                assert abs(float(g['mean']) - np.mean([float(r['floor'])for r in vals])) < 1e-12
    record = folder / 'verification.json'
    if check:
        old = json.loads(record.read_text())
        for k, r in stats.items():
            if isinstance(r, float):
                assert abs(r - old[k]) < 1e-10
            else:
                assert r == old[k]
    else:
        record.write_text(json.dumps(stats, indent=2) + '\n')
    print(stats)
    print((folder / 'summary.csv').read_text())


if __name__ == '__main__':
    output(ARCHIVE, OUT, True)
