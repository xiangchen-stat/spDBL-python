# SPDX-License-Identifier: MIT
"""Validation and positive-definite matrix operations shared by the models."""

from operator import index

import numpy as np
from scipy.linalg import cho_solve


def positive_int(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a positive integer")
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def array(value, ndim, name, shape=None):
    result = np.asarray(value, dtype=float)
    if result.ndim != ndim or not result.size or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite {ndim}-dimensional array")
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    return result


def symmetric(matrix):
    return (matrix + matrix.T) * 0.5


def covariance(value, size, name):
    matrix = array(value, 2, name, (size, size))
    if not np.allclose(matrix, matrix.T, rtol=1e-9, atol=1e-12):
        raise ValueError(f"{name} must be symmetric")
    matrix = symmetric(matrix)
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{name} must be positive definite") from exc
    return matrix


def solve_chol(lower, rhs):
    return cho_solve((lower, True), rhs, check_finite=False)


def new_inputs(value, dimension):
    x = array(np.atleast_2d(value), 2, "inputs")
    if x.shape[1] != dimension:
        raise ValueError(f"inputs must have {dimension} parameter columns")
    return x


def check_level(level):
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
