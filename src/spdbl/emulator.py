# SPDX-License-Identifier: MIT
"""Blockwise matrix-variate dynamic emulator with random-walk coefficients."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import invwishart, t

from ._numeric import (
    array,
    check_level,
    new_inputs,
    positive_int,
    solve_chol,
    symmetric,
)
from ._numeric import (
    covariance as check_covariance,
)


@dataclass
class Prediction:
    """Pointwise summaries, each with axes (time, run, site)."""

    mean: np.ndarray
    sd: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    level: float


@dataclass
class FilterState:
    mean: np.ndarray
    covariance: np.ndarray
    shape: float
    scale: float | np.ndarray


class LazyCoefficients:
    """Reproducible marginal trajectories, materialized one draw at a time."""

    def __init__(self, mean, left, right, seeds):
        self.mean = mean
        self.left = left
        self.right = right
        self.seeds = seeds
        self.shape = (len(seeds), *mean.shape)

    def __len__(self):
        return len(self.seeds)

    def __getitem__(self, draw):
        seed = self.seeds[draw]
        if np.ndim(seed):
            raise TypeError("Index lazy coefficients by a single posterior draw")
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(self.mean.shape)
        return self.mean + self.left @ noise @ self.right[draw].T


@dataclass
class PosteriorDraws:
    """Coefficients (draw, episode, coefficient, site within block).

    The right covariance is a scalar variance per draw for sigma2R, or
    a full block covariance per draw for the inverse-Wishart model.
    """

    theta: np.ndarray | LazyCoefficients
    covariance: np.ndarray

    def mean_coefficients(self):
        if isinstance(self.theta, np.ndarray):
            return self.theta.mean(axis=0)
        total = np.zeros(self.theta.shape[1:])
        for trajectory in self.theta:
            total += trajectory
        return total / len(self.theta)


def _blocks(values, width):
    times, runs, sites = values.shape
    return (
        values.reshape(times, runs, sites // width, width)
        .transpose(0, 2, 1, 3)
        .reshape(-1, runs, width)
    )


def _field(blocks, times):
    episodes, runs, width = blocks.shape
    return (
        blocks.reshape(times, episodes // times, runs, width)
        .transpose(0, 2, 1, 3)
        .reshape(times, runs, -1)
    )


def _ar_design(responses, width, order):
    lags = []
    for lag in range(order, 0, -1):
        values = np.ones_like(responses)
        values[lag:] = responses[:-lag]
        lags.append(_blocks(values, width))
    return np.concatenate(lags, axis=-1)


def _filter(y, design, input_cov, spatial_cov, model):
    episodes, runs, width = y.shape
    p = design.shape[-1]
    eye = np.eye(p)
    mean, cov, shape = np.ones((p, width)), eye, p + 3
    scale = np.eye(width) if model == "iw" else p + width
    spatial_chol = np.linalg.cholesky(spatial_cov)
    states = []
    for obs, f in zip(y, design):
        prior = cov + eye
        projected = f @ prior
        innovation_chol = np.linalg.cholesky(symmetric(projected @ f.T + input_cov))
        gain = solve_chol(innovation_chol, projected).T
        error = obs - f @ mean
        scatter = symmetric(error.T @ solve_chol(innovation_chol, error))
        mean = mean + gain @ error
        cov = symmetric(prior - gain @ projected)
        if model == "iw":
            shape += runs
            scale = scale + scatter
        else:
            shape += runs * width / 2
            scale += np.trace(solve_chol(spatial_chol, scatter)) / 2
        states.append(FilterState(mean, cov, shape, scale))

    means = np.stack([s.mean for s in states])
    covs = np.stack([s.covariance for s in states])
    gains = np.empty((episodes - 1, p, p))
    for i in range(episodes - 2, -1, -1):
        prior = covs[i] + eye
        gains[i] = solve_chol(np.linalg.cholesky(prior), covs[i]).T
        means[i] += gains[i] @ (means[i + 1] - states[i].mean)
        covs[i] = symmetric(covs[i] + gains[i] @ (covs[i + 1] - prior) @ gains[i].T)
    return states, means, covs, gains


@dataclass
class Emulator:
    """Fitted dynamic emulator. Construct with emulator_learn()."""

    inputs: np.ndarray
    blocks: np.ndarray
    design: np.ndarray
    grid: tuple
    times: int
    ar_order: int
    custom_design: bool
    covariance: str
    phi: float
    spatial_phi: float
    gp_sigma2: float
    gp_tau2: float
    input_chol: np.ndarray
    spatial_cov: np.ndarray
    full_cov: np.ndarray | None
    filtered: list
    smoothed_mean: np.ndarray
    smoothed_cov: np.ndarray
    backward_gain: np.ndarray

    def _weights(self, inputs):
        cross = self.gp_sigma2 * np.exp(-self.phi * cdist(self.inputs, inputs))
        weights = solve_chol(self.input_chol, cross).T
        conditional = self.gp_sigma2 + self.gp_tau2 - (weights * cross.T).sum(axis=1)
        return weights, conditional

    def _new_design(self, inputs, responses, design):
        if (responses is None) == (design is None):
            raise ValueError(
                "Supply exactly one of responses or design, or prepare a design GP"
            )
        e, _, p = self.design.shape
        if design is not None:
            return array(design, 3, "design", (e, len(inputs), p))
        if self.custom_design:
            raise ValueError(
                "Provide design for an emulator fitted with a custom design"
            )
        y = array(
            responses,
            3,
            "responses",
            (self.times, len(inputs), int(np.prod(self.grid))),
        )
        return _ar_design(y, self.blocks.shape[-1], self.ar_order)

    def predict(self, inputs, *, responses=None, design=None, level=None):
        """Predict with known AR rows. Pass level for Student-t prediction intervals."""
        x = new_inputs(inputs, self.inputs.shape[1])
        f = self._new_design(x, responses, design)
        weights, conditional = self._weights(x)
        h = f - weights @ self.design
        mean = _field(h @ self.smoothed_mean + weights @ self.blocks, self.times)
        if level is None:
            return mean
        check_level(level)
        last = self.filtered[-1]
        if self.covariance == "iw":
            df = last.shape - self.blocks.shape[-1] + 1
            column_scale = last.scale.diagonal() / df
        else:
            df = 2 * last.shape
            column_scale = self.spatial_cov.diagonal() * last.scale / last.shape
        row_scale = np.sum((h @ self.smoothed_cov) * h, axis=-1) + conditional
        scale = np.sqrt(_field(row_scale[:, :, None] * column_scale, self.times))
        half = t.ppf((1 + level) / 2, df) * scale
        return Prediction(
            mean, scale * np.sqrt(df / (df - 2)), mean - half, mean + half, level
        )

    def predict_mean_draws(self, inputs, posterior, *, responses=None, design=None):
        """Coefficient-conditioned prediction means (draw, time, run, site)."""
        x = new_inputs(inputs, self.inputs.shape[1])
        f = self._new_design(x, responses, design)
        weights, _ = self._weights(x)
        h = f - weights @ self.design
        base = weights @ self.blocks
        if posterior.theta.shape[1:] != self.smoothed_mean.shape:
            raise ValueError(
                "Posterior coefficient dimensions do not match this emulator"
            )
        return np.stack(
            [_field(base + h @ theta, self.times) for theta in posterior.theta]
        )

    def sample(self, n_draws=10, *, sampling="marginal", seed=None, keep_draws=True):
        """Sample smoothed marginals or joint backward coefficient trajectories."""
        n = positive_int(n_draws, "n_draws")
        if sampling not in ("marginal", "joint"):
            raise ValueError("sampling must be 'marginal' or 'joint'")
        if not isinstance(keep_draws, (bool, np.bool_)) or (
            not keep_draws and sampling == "joint"
        ):
            raise ValueError(
                "keep_draws must be boolean and joint sampling requires stored draws"
            )
        rng = np.random.default_rng(seed)
        last = self.filtered[-1]
        width = self.blocks.shape[-1]
        if self.covariance == "iw":
            right = invwishart.rvs(
                last.shape, last.scale, size=n, random_state=rng
            ).reshape(n, width, width)
            chol = np.linalg.cholesky(right)
        else:
            right = last.scale / rng.gamma(last.shape, size=n)
            chol = np.sqrt(right[:, None, None]) * np.linalg.cholesky(self.spatial_cov)
        if sampling == "marginal":
            lazy = LazyCoefficients(
                self.smoothed_mean,
                np.linalg.cholesky(self.smoothed_cov),
                chol,
                rng.integers(0, 2**63, n, dtype=np.uint64),
            )
            if not keep_draws:
                return PosteriorDraws(lazy, right)
            stored = np.empty(lazy.shape)
            for i in range(n):
                stored[i] = lazy[i]
            return PosteriorDraws(stored, right)
        theta = np.empty((n, *self.smoothed_mean.shape))
        for e in reversed(range(len(self.filtered))):
            mean, cov = self.smoothed_mean[e], self.smoothed_cov[e]
            if e < len(self.backward_gain):
                gain = self.backward_gain[e]
                state = self.filtered[e]
                mean = state.mean + gain @ (theta[:, e + 1] - state.mean)
                cov = symmetric(state.covariance - gain @ state.covariance)
            noise = rng.standard_normal(theta[:, e].shape)
            theta[:, e] = mean + np.linalg.cholesky(cov) @ noise @ chol.transpose(
                0, 2, 1
            )
        return PosteriorDraws(theta, right)

    def prepare(self, lower, upper, **kwargs):
        """Fit the offline design GP for simulator-free prediction and calibration."""
        from .design import calibration_prepare

        return calibration_prepare(self, lower, upper, **kwargs)


def emulator_learn(
    inputs,
    responses,
    nx,
    ny,
    *,
    episode_window=1,
    ar_order=2,
    covariance="iw",
    design=None,
    gp_tune=0.5,
    gp_sigma2=1.1,
    gp_tau2=1e-4,
    r_episode=None,
    r_field=None,
):
    """Fit the R spDBL block model to a (time, run, site) array.

    Site index is x * ny + y, with zero-based coordinates. Custom design
    matrices have shape (time * blocks_per_time, run, coefficient).
    """
    x = array(inputs, 2, "inputs").copy()
    y = array(responses, 3, "responses")
    nx, ny = positive_int(nx, "nx"), positive_int(ny, "ny")
    window = positive_int(episode_window, "episode_window")
    ar_order = positive_int(ar_order, "ar_order")
    if nx % window or ar_order not in (1, 2):
        raise ValueError("episode_window must divide nx and ar_order must be 1 or 2")
    if y.shape[1:] != (len(x), nx * ny) or len(x) < 2:
        raise ValueError(
            "responses must match the number of training runs and grid sites"
        )
    if covariance not in ("iw", "sigma2R"):
        raise ValueError("covariance must be 'iw' or 'sigma2R'")
    params = np.asarray([gp_tune, gp_sigma2, gp_tau2])
    if not np.isfinite(params).all() or np.any(params <= 0):
        raise ValueError("GP tuning, amplitude and nugget must be positive and finite")
    distances = cdist(x, x)
    if distances.max() == 0:
        raise ValueError("At least two distinct training inputs are required")
    phi = 3 / (gp_tune * distances.max())
    v = gp_sigma2 * np.exp(-phi * distances) + gp_tau2 * np.eye(len(x))
    width = ny * window
    coords = np.column_stack(np.divmod(np.arange(width), ny))
    diameter = np.hypot(window - 1, ny - 1)
    spatial_phi = 3 / (gp_tune * diameter) if diameter else 1.0
    if r_episode is None:
        r_episode = gp_sigma2 * np.exp(
            -spatial_phi * cdist(coords, coords)
        ) + gp_tau2 * np.eye(width)
    r_episode = check_covariance(r_episode, width, "r_episode")
    if r_field is not None:
        r_field = check_covariance(r_field, nx * ny, "r_field")
    blocks = _blocks(y.copy(), width)
    if design is None:
        f = _ar_design(y, width, ar_order)
    else:
        f = array(design, 3, "design").copy()
        if f.shape[:2] != blocks.shape[:2]:
            raise ValueError(
                "design must have one matrix per episode, with one row per run"
            )
    states, means, covs, gains = _filter(blocks, f, v, r_episode, covariance)
    return Emulator(
        x,
        blocks,
        f,
        (nx, ny),
        len(y),
        ar_order,
        design is not None,
        covariance,
        phi,
        spatial_phi,
        gp_sigma2,
        gp_tau2,
        np.linalg.cholesky(v),
        r_episode,
        r_field,
        states,
        means,
        covs,
        gains,
    )
