# SPDX-License-Identifier: MIT
"""Calibrated fields at held-out grid sites and off-grid coordinates."""

from dataclasses import dataclass

import numpy as np

from ._numeric import array, covariance, solve_chol, symmetric
from .calibration import _indices, _spatial
from .emulator import _field


@dataclass
class FieldDraws:
    """Latent emulator field, discrepancy and replicated observation draws."""

    y: np.ndarray
    u: np.ndarray
    z: np.ndarray


def _mapping(coords, grid, field):
    coords = array(coords, 2, "coords")
    dims = np.asarray(grid)
    if coords.shape[1] != 2 or np.any(coords < -0.5) or np.any(coords > dims - 0.5):
        raise ValueError(
            "coords must be (x, y) pairs inside the grid's cell boundaries"
        )
    if field == "cell":
        nearest = np.clip(np.floor(coords + 0.5).astype(int), 0, dims - 1)
        return (nearest[:, 0] * dims[1] + nearest[:, 1])[:, None], np.ones(
            (len(coords), 1)
        )
    if field != "bilinear":
        raise ValueError("field must be 'cell' or 'bilinear'")
    clipped = np.clip(coords, 0, dims - 1)
    left = clipped.astype(int)
    dx, dy = (clipped - left).T
    right = np.minimum(left + 1, dims - 1)
    ix, iy = left.T
    jx, jy = right.T
    cells = np.column_stack(
        (ix * dims[1] + iy, jx * dims[1] + iy, ix * dims[1] + jy, jx * dims[1] + jy)
    )
    weights = np.column_stack(
        ((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy)
    )
    return cells, weights


def _factor(cov, joint):
    if not joint:
        return np.sqrt(np.maximum(cov.diagonal(), 0))
    values, vectors = np.linalg.eigh(symmetric(cov))
    if values.min() < -1e-8 * max(1.0, np.max(abs(cov))):
        raise ValueError("Conditional covariance has a negative eigenvalue")
    return vectors * np.sqrt(np.maximum(values, 0))


def predict_sites(
    fit,
    *,
    sites=None,
    coords=None,
    discrepancy_kernel=None,
    field="cell",
    joint=False,
    m0=None,
    M0=None,
    seed=1234,
):
    """Predict at observation times. Grid coordinates and site indices are zero-based.

    With no targets, return the stored observed-site draws. With coordinates,
    discrepancy_kernel(a, b) supplies the covariance between rows of a and b.
    """
    if sites is None and coords is None:
        return FieldDraws(fit.y, fit.u, fit.z_rep)
    if sites is not None and coords is not None:
        raise ValueError("Choose either sites or coords")
    em = fit.prepared.emulator
    obs = fit.locations
    obs_cov = fit.U[np.ix_(obs, obs)]
    if sites is not None:
        sites = _indices(sites, int(np.prod(em.grid)), "sites")
        if np.intersect1d(obs, sites).size:
            raise ValueError("sites must be unobserved grid sites")
        cells, w = sites[:, None], np.ones((len(sites), 1))
        cross, targets = fit.U[np.ix_(obs, sites)], fit.U[np.ix_(sites, sites)]
    else:
        coords = array(coords, 2, "coords")
        cells, w = _mapping(coords, em.grid, field)
        if not callable(discrepancy_kernel):
            raise ValueError("Off-grid prediction requires discrepancy_kernel")
        obs_xy = np.column_stack(np.divmod(obs, em.grid[1]))

        def kernel(a, b):
            return array(
                discrepancy_kernel(a, b), 2, "discrepancy_kernel", (len(a), len(b))
            )

        if not np.allclose(kernel(obs_xy, obs_xy), obs_cov, rtol=1e-7, atol=1e-8):
            raise ValueError("discrepancy_kernel must reproduce U at observed sites")
        cross, targets = kernel(obs_xy, coords), kernel(coords, coords)
    k = len(cells)
    rng = np.random.default_rng(seed)

    def noise(factor):
        z = rng.standard_normal(k)
        return factor @ z if joint else factor * z

    m0 = np.zeros(k) if m0 is None else array(m0, 1, "m0", (k,))
    M0 = np.eye(k) if M0 is None else covariance(M0, k, "M0")
    initial = _factor(M0, joint)
    u_gain = solve_chol(np.linalg.cholesky(obs_cov), cross).T
    u_factor = _factor(targets - u_gain @ cross, joint)
    new = np.setdiff1d(cells[w > 0], obs)
    union = np.r_[obs, new]
    # Rows map the union's fields to the weighted target fields.
    lookup = {s: j for j, s in enumerate(union)}
    weights = np.zeros((k, len(union)))
    for i, (row, coeffs) in enumerate(zip(cells, w)):
        for site, weight in zip(row, coeffs):
            if weight:
                weights[i, lookup[site]] += weight
    r = _spatial(em, union)
    y = np.empty((len(fit.eta), em.times, k))
    u = np.empty_like(y)
    predicted_z = np.empty_like(y)
    for i, (eta, draw) in enumerate(zip(fit.eta, fit.emulator_draw)):
        cal = fit.prepared
        theta = cal.posterior.theta[draw]
        design, variance = cal.design_at(eta)
        a, q = em._weights(eta[None])
        mu = _field((design - a @ em.design) @ theta + a @ em.blocks, em.times)[
            :, 0, union
        ]
        base = cal.posterior.covariance[draw] * q[0] * r
        factors = (
            cal._design_factor(draw)[:, :, union] if cal.design_uncertainty else None
        )
        current = m0 + np.sqrt(fit.tau2_0[i]) * noise(initial)
        previous = fit.u0[i]
        for t, tau in enumerate(fit.tau2[i]):
            current = (
                current
                + u_gain @ (fit.u[i, t] - previous)
                + np.sqrt(tau) * noise(u_factor)
            )
            u[i, t], previous = current, fit.u[i, t]
            field_cov = (
                base
                if factors is None
                else base + variance[t, 0] * (factors[t].T @ factors[t])
            )
            # Condition only the unknown cells. Observed cells are already drawn.
            n = len(obs)
            proj = weights[:, n:]
            sigma_cross = field_cov[:n, n:] @ proj.T
            gain = solve_chol(np.linalg.cholesky(field_cov[:n, :n]), sigma_cross).T
            mean = (
                weights[:, :n] @ fit.y[i, t]
                + proj @ mu[t, n:]
                + gain @ (fit.y[i, t] - mu[t, :n])
            )
            cond = proj @ field_cov[n:, n:] @ proj.T - gain @ sigma_cross
            y[i, t] = mean + noise(_factor(cond, joint))
            predicted_z[i, t] = (
                y[i, t] + u[i, t] + np.sqrt(tau) * rng.standard_normal(k)
            )
    return FieldDraws(y, u, predicted_z)
