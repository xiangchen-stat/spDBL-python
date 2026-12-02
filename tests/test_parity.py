"""Cross-language regression checks against spDBL 1.2.1 at 4fb1a4f."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import gamma, multivariate_normal

from spdbl import emulator_learn, load_emulation
from spdbl.calibration import _stan_data

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIXTURES / "rectangular.json").read_text())


@pytest.mark.parametrize("model", ["iw", "sigma2R"])
def test_rectangular_reference(ref, model):
    em = emulator_learn(ref["x"], ref["y"], 3, 2, covariance=model)
    expected = ref[model]
    assert_allclose(em.design, expected["design"], atol=1e-15)
    assert_allclose(em.blocks, expected["blocks"], atol=1e-15)
    assert_allclose(
        [s.mean for s in em.filtered], expected["filtered_mean"], atol=1e-12
    )
    assert_allclose(
        [s.covariance for s in em.filtered], expected["filtered_cov"], atol=1e-12
    )
    assert_allclose(em.filtered[-1].shape, expected["shape"])
    assert_allclose(em.filtered[-1].scale, expected["scale"])
    assert_allclose(em.smoothed_mean, expected["smooth"], atol=1e-12)
    assert_allclose(em.smoothed_cov, expected["smooth_cov"], atol=1e-12)
    pred = em.predict(ref["xn"], responses=ref["yn"], level=0.95)
    for key, actual in [("pred", pred.mean), ("lower", pred.lower), ("sd", pred.sd)]:
        assert_allclose(actual, expected[key], atol=1e-10)


def test_quickstart():
    d = load_emulation()
    em = emulator_learn(d["x_train"], d["y_train"], d["nx"], d["ny"])
    pred = em.predict(d["x_test"], responses=d["y_test"])
    with gzip.open(FIXTURES / "emulation-predictions.bin.gz", "rb") as stream:
        truth = (
            np.frombuffer(stream.read(), dtype="<f8")
            .reshape(26, 100, 10)
            .transpose(0, 2, 1)
        )
    assert_allclose(pred, truth, rtol=2e-7, atol=2e-7)
    assert_allclose(np.sqrt(np.mean((pred - d["y_test"]) ** 2)), 0.1241679, atol=5e-8)


def test_design_gp_and_marginal_density(ref):
    em = emulator_learn(ref["x"], ref["y"], 3, 2, covariance="sigma2R")
    cal = em.prepare([0, 0], [1, 1], n_draws=1)
    gp = ref["gp"]
    cal.posterior.theta[0] = gp["theta"]
    cal.posterior.covariance[0] = gp["sigma2"][0]
    x = ref["xn"]
    f, factors = cal.design_at(x)
    assert_allclose(f[:, 0], gp["rows"], atol=3e-5)
    loc = np.array([4, 0])
    z = np.array(gp["z"])
    data = _stan_data(cal, 0, z, np.eye(6), loc, np.zeros(2), np.eye(2), 30, 2, 1)
    assert_allclose(data["design_covariance"], gp["design_covariance"], atol=5e-5)
    pred = cal.predict(x, level=0.9)
    assert_allclose(pred.mean, cal.predict(x), atol=1e-14)
    # Independent Gaussian density of the whole observation vector with a
    # random-walk discrepancy. R computes this by sequential Kalman filtering.
    eye = np.eye(2)
    tau = 1 / 15
    q = em._weights(np.asarray(x))[1][0]
    field = (
        data["sigma2"] * q * data["R_field"]
        + factors[:, 0, None, None] * data["design_covariance"]
    )
    cov = np.kron(tau * (1 + np.minimum.outer(np.arange(1, 4), np.arange(1, 4))), eye)
    for t in range(3):
        block = slice(2 * t, 2 * t + 2)
        cov[block, block] += field[t] + tau * eye
    lp = multivariate_normal.logpdf(
        z.ravel(), mean=pred.mean[:, 0, loc].ravel(), cov=cov
    )
    assert_allclose(
        lp + 4 * gamma.logpdf(15, a=30, scale=0.5), gp["log_density"], atol=4e-5
    )


@pytest.mark.parametrize("model", ["iw", "sigma2R"])
def test_sampling_law(ref, model):
    em = emulator_learn(ref["x"], ref["y"], 3, 2, covariance=model)
    for kind in ("marginal", "joint"):
        draws = em.sample(16000, sampling=kind, seed=31)
        cov = draws.covariance
        scale = cov[:, 0, 0] if model == "iw" else cov * em.spatial_cov[0, 0]
        centered = (draws.theta[:, :2, 0, 0] - em.smoothed_mean[:2, 0, 0]) / np.sqrt(
            scale[:, None]
        )
        expected = (
            0
            if kind == "marginal"
            else (em.backward_gain[0] @ em.smoothed_cov[1])[0, 0]
        )
        var1, var2 = em.smoothed_cov[:2, 0, 0]
        mc_se = np.sqrt((var1 * var2 + expected**2) / (len(centered) - 1))
        assert_allclose(np.cov(centered.T)[0, 1], expected, atol=5 * mc_se)
        assert_allclose(centered.var(axis=0), em.smoothed_cov[:2, 0, 0], rtol=0.04)


def test_singleton_and_custom_design():
    x = np.array([[0.0], [1.0]])
    y = np.array([[[0.1], [0.3]]])
    em = emulator_learn(x, y, 1, 1, ar_order=1, design=np.ones((1, 2, 1)))
    with pytest.raises(ValueError, match="custom design"):
        em.predict([0.5], responses=y[:, :1])
    assert em.predict([0.5], design=np.ones((1, 1, 1))).shape == (1, 1, 1)
    assert em.sample(1).theta.shape == (1, 1, 1, 1)


@pytest.mark.parametrize("model", ["iw", "sigma2R"])
def test_lazy_replays_stored_draws(ref, model):
    em = emulator_learn(ref["x"], ref["y"], 3, 2, covariance=model)
    stored = em.sample(3, seed=16)
    lazy = em.sample(3, seed=16, keep_draws=False)
    for idx in [2, 0, 1, 2]:
        np.testing.assert_array_equal(lazy.theta[idx], stored.theta[idx])
    assert_allclose(lazy.mean_coefficients(), stored.mean_coefficients())
    if model == "sigma2R":
        prep = em.prepare([0, 0], [1, 1], n_draws=3, seed=16, keep_draws=False)
        lazy_pred = prep.predict(ref["xn"], level=0.95)
        prep.posterior = stored
        assert_allclose(lazy_pred.sd, prep.predict(ref["xn"], level=0.95).sd)


def test_waic():
    from scipy.stats import norm, t

    from spdbl import MNIW, compute_analytical_waic, compute_sample_waic, mniw_update

    x = np.ones((3, 1))
    y = np.array([[-1.0], [0.0], [1.0]])
    post = mniw_update(y, x, MNIW(np.zeros((1, 1)), np.eye(1), np.eye(1), 3))
    assert_allclose(post.scale, [[3.0]])
    exact = compute_analytical_waic(y, x, post)
    assert_allclose(
        exact.pointwise["lppd"], t.logpdf(y[:, 0], 6, scale=np.sqrt(1.25 * 3 / 6))
    )
    rng = np.random.default_rng(42)
    variances = 3 / rng.chisquare(6, 6000)
    beta = np.sqrt(variances * 0.25) * rng.normal(size=6000)
    score = compute_sample_waic(
        y, x, beta[:, None, None], variances[:, None, None], return_log_lik=True
    )
    assert_allclose(
        score.log_lik[2], norm.logpdf(y[:, 0], beta[2], np.sqrt(variances[2]))
    )
    assert_allclose(score.waic, exact.waic, rtol=0.04)


def test_batched_prepared_predictions_with_fixed_parameters():
    from spdbl import load_calibration

    d = load_calibration()
    em = emulator_learn(
        d["x_train"],
        d["y_train"],
        d["nx"],
        d["ny"],
        covariance="sigma2R",
        episode_window=2,
    )
    cal = em.prepare(d["lower"], d["upper"], seed=123, n_draws=4)
    x = d["x_test"][:2]
    pred = cal.predict(x, level=0.95)
    for i in range(2):
        individual = cal.predict(x[i], level=0.95)
        assert_allclose(pred.mean[:, i : i + 1], individual.mean, atol=1e-12)
        assert_allclose(pred.sd[:, i : i + 1], individual.sd, atol=1e-12)
    invalid = x.copy()
    invalid[0, 2] += 0.01
    with pytest.raises(ValueError, match="bounds"):
        cal.predict(invalid)
