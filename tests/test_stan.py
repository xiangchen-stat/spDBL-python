"""Optional integration tests for real CmdStan fits."""

import json
from pathlib import Path

import numpy as np
import pytest

from spdbl import emulator_learn

cmdstanpy = pytest.importorskip("cmdstanpy")
try:
    cmdstanpy.cmdstan_path()
except ValueError:
    pytest.skip("CmdStan toolchain is optional", allow_module_level=True)


@pytest.mark.parametrize("marginal", [True, False])
def test_fit_recovery_and_resume(marginal, tmp_path):
    r = json.loads((Path(__file__).parent / "fixtures/rectangular.json").read_text())
    em = emulator_learn(r["x"], r["y"], 3, 2, covariance="sigma2R")
    cal = em.prepare([0, 0], [1, 1], n_draws=2)
    args = {
        "locations": [4, 0],
        "chains": 2,
        "iter_warmup": 60,
        "iter_sampling": 60,
        "mode_starts": 2,
        "draws_per_emulator": 6,
        "marginal_discrepancy": marginal,
        "checkpoint_dir": tmp_path,
    }
    fit = cal.fit(r["gp"]["z"], np.eye(6), **args)
    assert fit.y.shape == fit.u.shape == fit.z_rep.shape == (12, 3, 2)
    assert np.isfinite(fit.z_rep).all()
    np.testing.assert_array_equal(np.bincount(fit.emulator_draw), [6, 6])
    assert all("parameters" in diag for diag in fit.diagnostics)
    times = [p.stat().st_mtime_ns for p in sorted(tmp_path.iterdir())]
    resumed = cal.fit(r["gp"]["z"], np.eye(6), **args)
    np.testing.assert_array_equal(fit.y, resumed.y)
    assert times == [p.stat().st_mtime_ns for p in sorted(tmp_path.iterdir())]
    pred = fit.predict(sites=[2, 3], joint=True)
    assert pred.y.shape == (12, 3, 2)

    def kernel(a, b):
        return np.all(a[:, None] == b[None, :], axis=-1).astype(float)

    # Both corners are observed, so interpolation reproduces their sampled fields.
    corners = np.array([[2.0, 0.0], [0.0, 0.0]])
    off = fit.predict(coords=corners, field="bilinear", discrepancy_kernel=kernel)
    np.testing.assert_allclose(off.y, fit.y)
    middle = fit.predict(
        coords=[[0.5, 0.5]], field="bilinear", discrepancy_kernel=kernel
    )
    assert np.isfinite(middle.z).all()
