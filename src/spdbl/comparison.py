# SPDX-License-Identifier: MIT
"""Matrix-normal inverse-Wishart regression and row-wise WAIC."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaln, logsumexp, polygamma

from ._numeric import array, covariance, solve_chol, symmetric


@dataclass
class MNIW:
    """B | Sigma ~ MN(mean, row_cov, Sigma), Sigma ~ IW(df, scale)."""

    mean: np.ndarray
    row_cov: np.ndarray
    scale: np.ndarray
    df: float


@dataclass
class WAIC:
    waic: float
    lppd: float
    p_waic: float
    elpd_waic: float
    pointwise: dict
    log_lik: np.ndarray | None


def _data(y, x):
    y, x = array(y, 2, "y"), array(x, 2, "x")
    if len(x) != len(y):
        raise ValueError("x and y must have the same number of rows")
    return y, x


def _parameters(params, p, q):
    mean = array(params.mean, 2, "mean", (p, q))
    row_cov = covariance(params.row_cov, p, "row_cov")
    scale = covariance(params.scale, q, "scale")
    if not np.isfinite(params.df) or params.df <= q - 1:
        raise ValueError(
            "Inverse-Wishart df must exceed the response dimension minus one"
        )
    return mean, row_cov, scale, params.df


def mniw_update(y, x, prior, *, observation_cov=None):
    """Conjugate update of an MNIW prior, with optional correlated rows."""
    y, x = _data(y, x)
    mean, row_cov, scale, df = _parameters(prior, x.shape[1], y.shape[1])
    if observation_cov is not None:
        chol = np.linalg.cholesky(
            covariance(observation_cov, len(x), "observation_cov")
        )
        x = solve_triangular(chol, x, lower=True)
        y = solve_triangular(chol, y, lower=True)
    precision = solve_chol(np.linalg.cholesky(row_cov), np.eye(x.shape[1]))
    post_chol = np.linalg.cholesky(precision + x.T @ x)
    post_cov = solve_chol(post_chol, np.eye(x.shape[1]))
    post_mean = mean + post_cov @ x.T @ (y - x @ mean)
    shift = post_mean - mean
    residual = y - x @ post_mean
    post_scale = scale + shift.T @ precision @ shift + residual.T @ residual
    return MNIW(post_mean, post_cov, symmetric(post_scale), df + len(x))


def _scores(lppd, penalty, log_lik=None):
    if not np.isfinite(lppd).all() or not np.isfinite(penalty).all():
        raise ValueError("WAIC overflowed; rescale the data or posterior parameters")
    elpd = lppd - penalty
    rows = {"lppd": lppd, "p_waic": penalty, "elpd_waic": elpd, "waic": -2 * elpd}
    return WAIC(-2 * elpd.sum(), lppd.sum(), penalty.sum(), elpd.sum(), rows, log_lik)


def compute_analytical_waic(y, x, posterior):
    """Exact WAIC under the independent observation-row likelihood."""
    y, x = _data(y, x)
    q = y.shape[1]
    mean, row_cov, scale, df = _parameters(posterior, x.shape[1], q)
    h = np.sum((x @ np.linalg.cholesky(row_cov)) ** 2, axis=1)
    chol = np.linalg.cholesky(scale)
    whitened = solve_triangular(chol, (y - x @ mean).T, lower=True)
    d = np.sum(whitened**2, axis=0)
    lppd = (
        gammaln((df + 1) / 2)
        - gammaln((df - q + 1) / 2)
        - q / 2 * np.log(np.pi)
        - q / 2 * np.log1p(h)
        - np.log(chol.diagonal()).sum()
        - (df + 1) / 2 * np.log1p(d / (1 + h))
    )
    var_log_det = polygamma(1, (df - np.arange(q)) / 2).sum()
    penalty = (var_log_det + 2 * q * h**2 + 4 * h * df * d + 2 * df * d**2 - 4 * d) / 4
    return _scores(lppd, penalty)


def compute_sample_waic(y, x, coefficients, covariances, *, return_log_lik=False):
    """WAIC using paired coefficient and covariance arrays with draw axis first."""
    y, x = _data(y, x)
    b = array(coefficients, 3, "coefficients")
    draws, q = len(b), y.shape[1]
    if draws < 2 or b.shape[1:] != (x.shape[1], q):
        raise ValueError(
            "coefficients must have shape (draws >= 2, coefficients, responses)"
        )
    sigma = array(covariances, 3, "covariances", (draws, q, q))
    log_lik = np.empty((draws, len(x)))
    for i in range(draws):
        chol = np.linalg.cholesky(covariance(sigma[i], q, "covariances"))
        residual = solve_triangular(chol, (y - x @ b[i]).T, lower=True)
        log_lik[i] = (
            -(q * np.log(2 * np.pi) + (residual**2).sum(axis=0)) / 2
            - np.log(chol.diagonal()).sum()
        )
    return _scores(
        logsumexp(log_lik, axis=0) - np.log(draws),
        log_lik.var(axis=0, ddof=1),
        log_lik if return_log_lik else None,
    )
