# spDBL for Python

## Overview

spDBL is a native Python package for Bayesian emulation and calibration of spatiotemporal mechanistic models. The bundled epidemic example illustrates both tasks. Given simulator runs at known parameter values, what would the infection map look like at a new setting? Given noisy observations of infections, which parameter values are consistent with the data?

- **Emulation** learns from saved simulator runs. A Gaussian process interpolates across parameter settings, while a matrix-variate state-space model follows the field through time and across spatial blocks. NumPy and SciPy compute the emulator's posterior updates in closed form.
- **Calibration** uses the emulator to infer unknown simulator parameters from field observations. The model accounts for spatial discrepancy that evolves over time and for measurement noise. Stan samples the parameter posterior conditional on each emulator draw, so calibration can proceed without rerunning the simulator.

The Python implementation follows version 1.2.1 of the original R package and uses its two Stan calibration programs. [R repository](https://github.com/xiangchen-stat/spDBL) · [Reference commit](https://github.com/xiangchen-stat/spDBL/tree/4fb1a4f)

## Install version 1.2.0

```sh
python -m pip install "spdbl @ git+https://github.com/xiangchen-stat/spDBL-python.git@v1.2.0"
```

For development, clone the repository and install from its root directory.

```sh
python -m pip install -e .
```

Python 3.10 or newer is required. The calibration extra installs CmdStanPy. The second command builds CmdStan 2.40.0, the version used for the reference benchmark, with a local C++ toolchain.

```sh
python -m pip install -e '.[calibration]'
python -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.40.0')"
```

For an existing installation, set the `CMDSTAN` environment variable to the CmdStan directory.

## Python vignettes

The four Jupyter notebooks include worked examples and their saved Python outputs. Each runs independently with spDBL 1.2.0.

| Notebook | Worked example |
| --- | --- |
| [PDE emulation](vignettes/emulation.ipynb) | Predict 10 held-out runs on a 10 × 10 grid. Compare spatial maps, intervals for conditional means and intervals for new field values. |
| [Field-data calibration](vignettes/calibration.ipynb) | Validate the offline emulator, run the 500-draw single-transition example and plot parameter, discrepancy and field recovery. |
| [Calibration details](vignettes/calibration-details.ipynb) | Trace the two GPs through the field-data likelihood, verify a variance decomposition and predict at held-out sites and off-grid coordinates. |
| [Model comparison](vignettes/model-comparison.ipynb) | Compare four regressions by analytical WAIC, check against 4,000 posterior draws and reproduce the score with ArviZ. |

To run the notebooks, clone the default branch and launch JupyterLab from the repository root in the same Python environment as spDBL. The two calibration notebooks also use the CmdStan installation described above. The optional ArviZ check uses its 0.x API.

```sh
python -m pip install jupyterlab matplotlib
python -m pip install "arviz>=0.18,<1"  # optional
python -m jupyterlab vignettes
```

## Reproduce the R emulation example

```python
import numpy as np
from spdbl import emulator_learn, load_emulation

d = load_emulation()
em = emulator_learn(d["x_train"], d["y_train"], d["nx"], d["ny"])
pred = em.predict(d["x_test"], responses=d["y_test"], level=0.95)
rmse = np.sqrt(np.mean((pred.mean - d["y_test"]) ** 2))
print(pred.mean.shape, round(rmse, 7))  # (26, 10, 100) 0.1241679
```

Training inputs have shape `(run, parameter)`. Simulator fields and predictions have shape `(time, run, site)`. The zero-based site index is `x * ny + y`. At each time, the emulator visits consecutive strips of `ny * episode_window` sites. The window must divide `nx`.

This example uses lagged held-out responses to construct autoregressive design rows. You can also pass `design=` with shape `(episode, run, coefficient)` to supply those rows directly. The default fit uses an inverse-Wishart covariance and an AR(2) design. Known-design prediction intervals are pointwise Student-t intervals.

## Predict from parameter inputs alone

```python
from spdbl import load_calibration, emulator_learn

d = load_calibration()
em = emulator_learn(
    d["x_train"], d["y_train"], d["nx"], d["ny"],
    covariance="sigma2R", episode_window=2,
)
prepared = em.prepare(d["lower"], d["upper"], n_draws=20, seed=1)
pred = prepared.predict(d["x_test"], level=0.95)
scores = prepared.validate(d["x_test"], d["y_test"])
```

The prepared emulator fits a Matérn 5/2 Gaussian process to each time step's training design rows. It handles fixed parameters when the corresponding lower and upper bounds coincide. `predict` combines design uncertainty, field variability, and variation across emulator draws. Its intervals use the Gaussian approximation from the predictive mixture's mean and variance. `validate` reports RMSE, coverage, and average interval width.

Use `sampling="joint"` in `prepare` for backward-sampled coefficient paths with dependence across episodes. The default marginal sampler shares one covariance draw across episodes. With marginal sampling, `keep_draws=False` regenerates each coefficient trajectory from its saved seed when needed. For known designs, `em.sample(...)` and `em.predict_mean_draws(...)` expose the coefficient-conditioned prediction means. Python seeds reproduce Python draws.

## Calibrate to field observations

With the prepared model above and a configured CmdStan installation, run the following. The observation matrix `z` has axes `(time, observed site)`. Its columns follow `locations`, and `U` is the discrepancy covariance on the full grid.

```python
fit = prepared.fit(
    d["z"], d["U"], locations=d["locations"],
    chains=4, iter_warmup=1000, iter_sampling=1000,
    draws_per_emulator=200, seed=1,
    checkpoint_dir="calibration-checkpoints",
)
print(fit.summary())         # posterior means and central 95% intervals for eta
print(fit.diagnostics[0])    # diagnostics of the first conditional fit
fields = fit.predict()       # y, u, z with axes (draw, time, observed site)
```

Each emulator draw gets its own conditional NUTS fit. The package pools equal numbers of posterior samples from each fit. `iter_sampling` counts iterations after warmup **per chain**. Multiple chains with sufficient iterations support per-conditional R-hat and effective sample size diagnostics. `init="mode"` uses multiple optimizer starts before sampling. The default integrates out discrepancy states and recovers trajectories by backward sampling. Set `marginal_discrepancy=False` to sample the states explicitly. Set `parallel_draws` to run several conditional fits concurrently. A checkpoint is written atomically after each conditional fit and reused when its model, data, and settings match.

When only some sites have observations, use `fit.predict(sites=[...])` for held-out grid sites. For off-grid points, use `fit.predict(coords=[(x, y), ...], field="bilinear", discrepancy_kernel=kernel)`, where `kernel(a, b)` returns the discrepancy covariance between two arrays of coordinates and reproduces the observed submatrix of `U`. Coordinates use zero-based cell centers. Cell-average prediction is also available with `field="cell"`. Set `joint=True` when computing spatial sums or contrasts. These predictions use the observation times.

## Model comparison

`mniw_update` updates a matrix-normal inverse-Wishart prior. `compute_analytical_waic` scores independent multivariate regression rows from an MNIW posterior. `compute_sample_waic` accepts paired coefficient and covariance draws with draw axis first and can return the draw-by-observation log likelihood. The likelihood for these scores assumes independent rows.

## Verification and provenance

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

The tests compare both covariance models against saved R results, including intermediate filter and smoother matrices, prediction intervals, a calibration log density, and all 26,000 predictions from the R quick-start. With CmdStanPy and CmdStan available, the suite also runs both calibration models, recovers fields, and checks checkpoint resume. Emulation tests run from the packaged data and fixtures.

`tools/export_reference.R` regenerates the reference outputs using the installed R package at version 1.2.1 and jsonlite. `tools/export_data.py` converts the bundled examples from a reference checkout at `spDBL/` using the development dependency `rdata`. The Python package installs and runs independently of that checkout.

The Python implementation, example data and Stan programs carry the upstream MIT license.

The manuscript's Listing 1 has a full-data pilot, a manuscript-length runner, and a same-draw comparison against the R implementation. [Benchmark commands and results](benchmarks/README.md)

## References

- Banerjee, S., Chen, X., Frankenburg, I., and Zhou, D. (2025). Dynamic Bayesian Learning for Spatiotemporal Mechanistic Models. *Journal of Machine Learning Research*, 26(146), 1–43. [Article and BibTeX](https://jmlr.org/papers/v26/22-0896.html)
- Chen, X., and Banerjee, S. *spDBL: Dynamic Bayesian Learning for Spatiotemporal Mechanistic Models*. R package. [CRAN DOI](https://doi.org/10.32614/CRAN.package.spDBL) · [R function reference](https://xiangchen-stat.github.io/spDBL/reference/index.html)
