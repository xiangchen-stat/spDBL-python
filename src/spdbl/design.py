# SPDX-License-Identifier: MIT
"""Offline Gaussian processes for autoregressive designs at untried inputs."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.stats import norm

from ._numeric import array, check_level, new_inputs, solve_chol
from .emulator import Emulator, PosteriorDraws, Prediction, _field


def _kernel(dist2, lengthscale, kernel):
    r2 = (dist2 / lengthscale**2).sum(axis=-1)
    if kernel == "sqexp":
        return np.exp(-0.5 * r2)
    a = np.sqrt(5 * r2)
    return (1 + a + a**2 / 3) * np.exp(-a)


@dataclass
class _Group:
    lengthscale: np.ndarray
    chol: np.ndarray
    alpha: np.ndarray
    whitened: np.ndarray
    center: np.ndarray
    loo_errors: np.ndarray


def _fit_group(x, targets, kernel):
    n, dimension = x.shape
    dist2 = (x[:, None, :] - x[None, :, :]) ** 2
    center = targets.mean(axis=0)
    centered = targets - center
    scales = targets.std(axis=0, ddof=1)
    varying = scales > 1e-10
    eye = np.eye(n)
    lengthscale = np.full(dimension, 0.5)
    nugget = 1e-4
    if varying.any():
        standardized = centered[:, varying] / scales[varying]
        gram = standardized @ standardized.T / varying.sum()

        def objective(log_params):
            lengths, noise = np.exp(log_params[:-1]), np.exp(log_params[-1])
            k = _kernel(dist2, lengths, kernel)
            chol = np.linalg.cholesky(k + noise * eye)
            inv = solve_chol(chol, eye)
            value = 2 * np.log(chol.diagonal()).sum() + np.sum(inv * gram)
            # Derivative of log|K| + trace(inv(K) Gram) w.r.t. log parameters.
            sensitivity = inv - inv @ gram @ inv
            scaled = dist2 / lengths**2
            factor = k
            if kernel == "matern52":
                a = np.sqrt(5 * scaled.sum(axis=-1))
                factor = (5 / 3) * (1 + a) * np.exp(-a)
            grad = np.einsum("ij,ij,ijd->d", sensitivity, factor, scaled)
            return value, np.r_[grad, noise * np.trace(sensitivity)]

        bounds = [(np.log(0.03), np.log(5))] * dimension + [(np.log(1e-8), np.log(0.2))]
        fits = [
            minimize(
                objective,
                np.log(np.r_[np.full(dimension, start), 1e-4]),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
            )
            for start in (0.2, 0.5, 1.0)
        ]
        best = min(fits, key=lambda f: f.fun if np.isfinite(f.fun) else np.inf)
        if not np.isfinite(best.fun):
            raise RuntimeError("Design GP optimization produced no finite fit")
        lengthscale, nugget = np.exp(best.x[:-1]), np.exp(best.x[-1])
    chol = np.linalg.cholesky(_kernel(dist2, lengthscale, kernel) + nugget * eye)
    whitened = solve_triangular(chol, centered, lower=True)
    alpha = solve_triangular(chol.T, whitened)
    loo = alpha / solve_chol(chol, eye).diagonal()[:, None]
    return _Group(lengthscale, chol, alpha, whitened, center, loo)


@dataclass
class PreparedEmulator:
    emulator: Emulator
    posterior: PosteriorDraws
    lower: np.ndarray
    upper: np.ndarray
    active: np.ndarray
    scaled_inputs: np.ndarray
    kernel: str
    groups: list
    time_group: np.ndarray
    design_uncertainty: bool

    @property
    def loo_rmse(self):
        """Leave-one-out RMSE across the design columns and training runs."""
        return np.sqrt(
            np.mean(np.concatenate([g.loo_errors for g in self.groups], axis=1) ** 2)
        )

    def design_at(self, inputs):
        """Return episode design means (episode, run, p) and variance factors (time, run)."""
        x = new_inputs(inputs, len(self.lower))
        if np.any(x < self.lower) or np.any(x > self.upper):
            raise ValueError("New inputs exceed design GP bounds")
        unit = (x[:, self.active] - self.lower[self.active]) / (
            self.upper - self.lower
        )[self.active]
        dist2 = (self.scaled_inputs[:, None] - unit[None, :]) ** 2
        p = self.emulator.design.shape[-1]
        designs, factors = [], []
        for group in self.groups:
            k = _kernel(dist2, group.lengthscale, self.kernel)
            means = group.center + k.T @ group.alpha
            designs.append(means.reshape(len(x), -1, p).transpose(1, 0, 2))
            whitened = solve_triangular(group.chol, k, lower=True)
            factors.append(np.maximum(0, 1 - np.sum(whitened**2, axis=0)))
        return np.concatenate(designs), np.stack(factors)[self.time_group]

    def _design_factor(self, draw):
        em = self.emulator
        e, n, p = em.design.shape
        whitened = np.concatenate([g.whitened for g in self.groups], axis=1)
        w = whitened.reshape(n, e, p).transpose(1, 0, 2)
        return _field(w @ self.posterior.theta[draw] / np.sqrt(n), em.times)

    def predict(self, inputs, *, level=None):
        """Predict without simulator responses. Optional Gaussian moment intervals."""
        em = self.emulator
        x = new_inputs(inputs, len(self.lower))
        design, variance = self.design_at(x)
        weights, q = em._weights(x)
        residual_design = design - weights @ em.design
        base = weights @ em.blocks
        if level is None:
            return _field(
                base + residual_design @ self.posterior.mean_coefficients(), em.times
            )
        check_level(level)
        mean = np.zeros((em.times, len(x), int(np.prod(em.grid))))
        between = np.zeros_like(mean)
        within = np.zeros_like(mean)
        spatial = (
            em.gp_sigma2 + em.gp_tau2 if em.full_cov is None else em.full_cov.diagonal()
        )
        for m, theta in enumerate(self.posterior.theta):
            mu = _field(base + residual_design @ theta, em.times)
            delta = mu - mean
            mean += delta / (m + 1)
            between += delta * (mu - mean)
            within += self.posterior.covariance[m] * q[:, None] * spatial
            if self.design_uncertainty:
                factor = self._design_factor(m)
                within += variance[:, :, None] * np.sum(factor**2, axis=1)[:, None, :]
        sd = np.sqrt(np.maximum((within + between) / len(self.posterior.theta), 0))
        half = norm.ppf((1 + level) / 2) * sd
        return Prediction(mean, sd, mean - half, mean + half, level)

    def validate(self, inputs, responses, *, level=0.95):
        """Compute field RMSE, pointwise interval coverage and mean interval width."""
        pred = self.predict(inputs, level=level)
        y = array(responses, 3, "responses", pred.mean.shape)
        return {
            "rmse": np.sqrt(np.mean((pred.mean - y) ** 2)),
            "coverage": np.mean((pred.lower <= y) & (y <= pred.upper)),
            "width": np.mean(pred.upper - pred.lower),
        }

    def fit(self, z, U, **kwargs):
        """Calibrate the prepared model to field observations using CmdStan."""
        from .calibration import calibration_fit

        return calibration_fit(self, z, U, **kwargs)


def calibration_prepare(
    emulator,
    lower,
    upper,
    *,
    n_draws=10,
    seed=1234,
    sampling="marginal",
    design_kernel="matern52",
    design_groups="time",
    design_uncertainty=True,
    keep_draws=True,
):
    """Learn the offline design and sample coefficients of a sigma2R emulator."""
    em = emulator
    if em.covariance != "sigma2R":
        raise ValueError("Preparation requires covariance='sigma2R'")
    if design_kernel not in ("sqexp", "matern52") or design_groups not in (
        "time",
        "shared",
    ):
        raise ValueError("Invalid design_kernel or design_groups")
    if not isinstance(design_uncertainty, (bool, np.bool_)):
        raise TypeError("design_uncertainty must be boolean")
    d = em.inputs.shape[1]
    lower, upper = (
        array(lower, 1, "lower", (d,)).copy(),
        array(upper, 1, "upper", (d,)).copy(),
    )
    active = np.flatnonzero(upper > lower)
    if not len(active) or (em.inputs < lower).any() or (em.inputs > upper).any():
        raise ValueError(
            "Bounds must contain training data and at least one free parameter"
        )
    unit = (em.inputs[:, active] - lower[active]) / (upper - lower)[active]
    posterior = em.sample(n_draws, sampling=sampling, seed=seed, keep_draws=keep_draws)
    group_count = em.times if design_groups == "time" else 1
    groups = []
    for chunk in np.split(em.design, group_count, axis=0):
        targets = chunk.transpose(1, 0, 2).reshape(len(unit), -1)
        groups.append(_fit_group(unit, targets, design_kernel))
    time_group = (
        np.arange(em.times)
        if design_groups == "time"
        else np.zeros(em.times, dtype=int)
    )
    return PreparedEmulator(
        em,
        posterior,
        lower,
        upper,
        active,
        unit,
        design_kernel,
        groups,
        time_group,
        design_uncertainty,
    )
