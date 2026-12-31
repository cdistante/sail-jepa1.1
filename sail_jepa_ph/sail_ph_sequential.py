"""Sequential PH Pairwise action selection on a complete, screened 3x3 grid.

Both corrections are independently fit and screened on the full grid.
Inputs contain no realized responses, labels or outcome-derived masks.
"""
import numpy as np


def select(commands, nominal, weighted_delta, differential_delta):
    """Return weighted and final action indices for one grid or aligned batches.

    Preserve the exact physical rudder of the weighted minimum. Within that
    three-command row, minimize nominal cost plus differential correction.
    Exact ties follow input order. Reject malformed or incomplete grids.
    """
    u = np.asarray(commands)
    p, w, d = (np.asarray(z, dtype=np.float64) for z in (nominal, weighted_delta, differential_delta))
    if p.shape[-1:] != (9,) or u.shape != p.shape+(2,) or p.shape != w.shape or p.shape != d.shape:
        raise ValueError('Expected aligned costs (...,9) and commands (...,9,2)')
    if not all(np.isfinite(v).all() for v in (u,p,w,d)):
        raise ValueError('A complete finite grid is required')
    same = u[..., :, None, :] == u[..., None, :, :]
    if not ((same.sum(axis=-2)==3).all() and (same.all(axis=-1).sum(axis=-1)==1).all()):
        raise ValueError('Commands must form a full 3 by 3 Cartesian product')
    a, b = p+w, p+d
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Non-finite screened cost')
    first = np.argmin(a, axis=-1)
    rudders = u[...,0]
    locked = np.take_along_axis(rudders,first[...,None],axis=-1)
    final = np.argmin(np.where(rudders==locked, b, np.inf), axis=-1)
    return first, final
