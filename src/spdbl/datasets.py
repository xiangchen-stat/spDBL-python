# SPDX-License-Identifier: MIT
"""Packaged reference datasets with time-major simulator responses."""

from importlib.resources import files

import numpy as np


def _load(name):
    with (
        files("spdbl").joinpath("data", name).open("rb") as stream,
        np.load(stream) as data,
    ):
        result = dict(data)
    for key in ("nx", "ny"):
        result[key] = int(result[key])
    return result


def load_emulation():
    """Training and held-out simulator inputs and outputs on the 10 by 10 grid."""
    return _load("emulation.npz")


def load_calibration():
    """6 by 6 calibration data, including field observations and zero-based locations."""
    return _load("calibration.npz")
