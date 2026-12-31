"""Independent deployment fit for a 3 by 3 grid. The training fit is in sail_ph_pairrank."""
from itertools import product

import numpy as np

LOCAL_NODES = np.array(list(product((-1.0, 0.0, 1.0), repeat=2)))


def quadratic_basis(coordinates):
    a = np.asarray(coordinates, dtype=float)
    x, y = a[..., 0], a[..., 1]
    return np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=-1)


def forecast_hessian(coefficients):
    return np.array([[2. * coefficients[3], coefficients[4]], [coefficients[4], 2. * coefficients[5]]])


def fit_local_objective(values, limit, *, coordinates=LOCAL_NODES, flap_regularization=.015,
                        valid=None, return_details=False):
    """Fit, regularize Hff, and eigen-clip the learned correction in normalized units."""
    values, coordinates = np.asarray(values, dtype=float), np.asarray(coordinates, dtype=float)
    if values.shape != (9,) or coordinates.shape != (9, 2):
        raise ValueError('Nine forecast grid scores and command coordinates are required')
    mask = np.ones(9, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if mask.shape != (9,) or not np.isfinite(values[mask]).all() or not np.isfinite(coordinates[mask]).all():
        raise ValueError('The chart-safe forecast grid contains invalid scores')
    basis = quadratic_basis(coordinates[mask])
    if len(basis) < 6 or np.linalg.matrix_rank(basis) < 6:
        raise ValueError('Chart-safe forecast grid has insufficient independent samples')
    centered = values[mask] - values[mask].mean()
    # Hff equals twice the coefficient of y² in the normalized coordinates.
    hff = np.zeros(6)
    hff[5] = 2. * np.sqrt(flap_regularization)
    coefficients = np.linalg.lstsq(np.vstack((basis, hff)), np.r_[centered, 0.], rcond=None)[0]
    raw_error = float(np.sqrt(np.mean((basis @ coefficients - centered)**2)))
    eigenvalues, vectors = np.linalg.eigh(forecast_hessian(coefficients))
    projected = (vectors * np.maximum(eigenvalues, 0.)) @ vectors.T
    coefficients[3:] = (projected[0, 0] / 2., projected[0, 1], projected[1, 1] / 2.)
    residual = basis @ coefficients - centered
    projected_error = float(np.sqrt(np.mean((residual - residual.mean())**2)))
    error = projected_error
    coefficients[0] = 0.
    norm = float(abs(coefficients).sum())
    if norm > limit:
        coefficients *= limit / norm
    details = dict(raw_min_hessian_eigenvalue=float(eigenvalues[0]),
                   deployed_min_hessian_eigenvalue=float(np.linalg.eigvalsh(forecast_hessian(coefficients))[0]),
                   samples=int(mask.sum()), raw_fit_rmse=raw_error, projected_fit_rmse=projected_error,
                   cost_cap_applied=norm > limit,
                   flap_curvature=float(2 * coefficients[5]))
    return (coefficients, error, details) if return_details else (coefficients, error)


def project(xy, raw):
    coef, error, details = fit_local_objective(
        raw, .12, coordinates=xy, flap_regularization=.015,
        return_details=True)
    enabled = bool(error <= .020 and abs(coef).max() >= 1.e-7)
    if not enabled:
        coef = np.zeros(6)
    return coef, enabled, float(error), bool(details["cost_cap_applied"])
