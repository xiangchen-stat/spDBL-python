# SPDX-License-Identifier: MIT
"""Modular Stan calibration and conditional Gaussian field recovery."""

import hashlib
import json
import os
import platform
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.spatial.distance import cdist

from ._numeric import array, covariance, positive_int, solve_chol, symmetric


def _model(marginal):
    try:
        from cmdstanpy import CmdStanModel, cmdstan_path
    except ImportError as exc:
        raise ImportError(
            "Calibration requires spdbl[calibration] and CmdStan"
        ) from exc
    name = "calibration_marginal" if marginal else "calibration_offline"
    source = files("spdbl").joinpath("stan", name + ".stan").read_bytes()
    key = hashlib.sha256(
        source + str((cmdstan_path(), platform.platform())).encode()
    ).hexdigest()[:20]
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "spdbl" / key
    cache.mkdir(parents=True, exist_ok=True)
    executable = cache / (name + (".exe" if os.name == "nt" else ""))
    if not executable.exists():
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            path = Path(temp) / (name + ".stan")
            path.write_bytes(source)
            compiled = CmdStanModel(stan_file=str(path))
            os.replace(compiled.exe_file, executable)
    return CmdStanModel(exe_file=str(executable))


def _indices(value, size, name):
    items = np.asarray(value)
    if (
        items.ndim != 1
        or not items.size
        or items.dtype.kind not in "iu"
        or len(np.unique(items)) != len(items)
        or items.min() < 0
        or items.max() >= size
    ):
        raise ValueError(f"{name} must be distinct zero-based indices in range")
    return items.astype(int)


def _spatial(em, sites):
    if em.full_cov is not None:
        return em.full_cov[np.ix_(sites, sites)]
    xy = np.column_stack(np.divmod(sites, em.grid[1]))
    return em.gp_sigma2 * np.exp(-em.spatial_phi * cdist(xy, xy)) + em.gp_tau2 * np.eye(
        len(sites)
    )


def _stan_data(prepared, draw, z, U, locations, m0, M0, n0, d0, discount):
    em = prepared.emulator
    episodes, runs, p = em.design.shape
    width = em.blocks.shape[-1]
    sites = int(np.prod(em.grid))
    theta = prepared.posterior.theta[draw]
    residual = em.blocks - em.design @ theta
    weights = np.stack([solve_chol(em.input_chol, block) for block in residual])
    design_cov = np.zeros((em.times, len(locations), len(locations)))
    if prepared.design_uncertainty:
        factors = prepared._design_factor(draw)[:, :, locations]
        design_cov = factors.transpose(0, 2, 1) @ factors
    return {
        "N": runs,
        "D_full": em.inputs.shape[1],
        "D": len(prepared.active),
        "T": em.times,
        "S_full": sites,
        "S": len(locations),
        "B": sites // width,
        "C": width,
        "P": p,
        "E": episodes,
        "active": prepared.active + 1,
        "eta_lower": prepared.lower,
        "eta_upper": prepared.upper,
        "input": em.inputs,
        "predictor_x": prepared.scaled_inputs,
        "G": len(prepared.groups),
        "time_group": prepared.time_group + 1,
        "design_kernel": 2 if prepared.kernel == "matern52" else 1,
        "lengthscale": np.stack([g.lengthscale for g in prepared.groups]),
        "predictor_center": np.concatenate([g.center for g in prepared.groups]),
        "predictor_alpha": np.concatenate([g.alpha for g in prepared.groups], axis=1),
        "predictor_L": np.stack([g.chol for g in prepared.groups]),
        "design_covariance": design_cov,
        "theta": theta,
        "residual_weights": weights,
        "block_cols": np.arange(1, sites + 1).reshape(-1, width),
        "locations": locations + 1,
        "phi_para": em.phi,
        "gp_sigma2": em.gp_sigma2,
        "gp_tau2": em.gp_tau2,
        "sigma2": prepared.posterior.covariance[draw],
        "L_V": em.input_chol,
        "R_field": _spatial(em, locations),
        "L_U": np.linalg.cholesky(U[np.ix_(locations, locations)]),
        "L_M0": np.linalg.cholesky(M0),
        "m0": m0,
        "z": z,
        "n0": n0,
        "d0": d0,
        "discount": discount,
    }


def _normal(mean, cov, rng):
    return mean + np.linalg.cholesky(symmetric(cov)) @ rng.standard_normal(len(mean))


def _recover_states(mu, field_cov, tau, z, U, m0, M0, rng):
    means, covs, priors = [m0], [tau[0] * M0], []
    eye = np.eye(len(m0))
    for t, variance in enumerate(tau[1:]):
        prior = covs[-1] + variance * U
        chol = np.linalg.cholesky(prior + field_cov[t] + variance * eye)
        gain = solve_chol(chol, prior).T
        means.append(means[-1] + gain @ (z[t] - mu[t] - means[-1]))
        covs.append(symmetric(prior - gain @ prior))
        priors.append(prior)
    states = np.empty_like(means)
    states[-1] = _normal(means[-1], covs[-1], rng)
    for t in reversed(range(len(mu))):
        gain = solve_chol(np.linalg.cholesky(priors[t]), covs[t]).T
        mean = means[t] + gain @ (states[t + 1] - means[t])
        states[t] = _normal(mean, covs[t] - gain @ covs[t], rng)
    return states


def _starts(model, data, chains, init, mode_starts, marginal, rng):
    def start(unit):
        values = {
            "eta_unit": unit,
            "precision": np.full(data["T"] + 1, data["n0"] / data["d0"]),
        }
        if not marginal:
            values["u_std"] = np.zeros((data["T"] + 1, data["S"]))
        return values

    if init == "midpoint":
        return [start(np.full(data["D"], 0.5)) for _ in range(chains)]
    if init == "random":
        return [start(rng.uniform(0.01, 0.99, data["D"])) for _ in range(chains)]
    best_lp = -np.inf
    best = None
    for _ in range(mode_starts):
        initial = start(rng.uniform(0.01, 0.99, data["D"]))
        try:
            fit = model.optimize(
                data=data,
                inits=initial,
                seed=int(rng.integers(1, 2**31)),
                algorithm="lbfgs",
                sig_figs=17,
                show_console=False,
            )
        except RuntimeError:
            continue
        lp = fit.optimized_params_dict["lp__"]
        if lp > best_lp:
            best_lp = lp
            best = {key: fit.stan_variable(key) for key in initial}
    if best is None:
        raise RuntimeError("All calibration mode searches failed")
    return [
        {
            **best,
            "eta_unit": np.clip(
                best["eta_unit"] + rng.normal(0, 0.002, data["D"]), 1e-6, 1 - 1e-6
            ),
        }
        for _ in range(chains)
    ]


@dataclass
class CalibrationFit:
    """Equally weighted draws. Fields have axes (posterior draw, time, observed site)."""

    eta: np.ndarray
    tau2: np.ndarray
    tau2_0: np.ndarray
    u: np.ndarray
    u0: np.ndarray
    y: np.ndarray
    z_rep: np.ndarray
    emulator_draw: np.ndarray
    chain: np.ndarray
    iteration: np.ndarray
    diagnostics: list
    prepared: object
    locations: np.ndarray
    U: np.ndarray

    def predict(self, **kwargs):
        """Recover observed fields or predict at sites or off-grid coordinates."""
        from .spatial import predict_sites

        return predict_sites(self, **kwargs)

    def summary(self):
        """Marginal parameter means and central 95% posterior intervals."""
        return {
            "mean": self.eta.mean(axis=0),
            "lower": np.quantile(self.eta, 0.025, axis=0),
            "upper": np.quantile(self.eta, 0.975, axis=0),
        }


def calibration_fit(
    prepared,
    z,
    U,
    *,
    iter_sampling,
    iter_warmup=None,
    chains=4,
    draws_per_emulator=None,
    draws=None,
    locations=None,
    seed=1234,
    n0=30.0,
    d0=2.0,
    discount=1.0,
    m0=None,
    M0=None,
    marginal_discrepancy=True,
    init="mode",
    mode_starts=20,
    checkpoint_dir=None,
    parallel_draws=1,
):
    """Run one NUTS fit per emulator draw and recover fields at the observed sites.

    iter_sampling counts post-warmup iterations per chain. diagnostics contains
    the per-conditional chain diagnostics, before draws are subsampled for pooling.
    """
    em = prepared.emulator
    sites = int(np.prod(em.grid))
    n = positive_int(iter_sampling, "iter_sampling")
    chains = positive_int(chains, "chains")
    warm = n if iter_warmup is None else iter_warmup
    if warm != 0:
        warm = positive_int(warm, "iter_warmup")
    if init not in ("mode", "random", "midpoint"):
        raise ValueError("init must be 'mode', 'random' or 'midpoint'")
    mode_starts = positive_int(mode_starts, "mode_starts")
    if (
        not np.all(np.isfinite([n0, d0, discount]))
        or min(n0, d0) <= 0
        or not 0 < discount <= 1
    ):
        raise ValueError("Invalid calibration prior")
    m = len(prepared.posterior.theta)
    draws = np.arange(m) if draws is None else _indices(draws, m, "draws")
    locations = (
        np.arange(sites)
        if locations is None
        else _indices(locations, sites, "locations")
    )
    k = len(locations)
    z = array(z, 2, "z", (em.times, k))
    U = covariance(U, sites, "U")
    m0 = np.zeros(k) if m0 is None else array(m0, 1, "m0", (k,))
    M0 = np.eye(k) if M0 is None else covariance(M0, k, "M0")
    keep = (
        min(200, n * chains)
        if draws_per_emulator is None
        else positive_int(draws_per_emulator, "draws_per_emulator")
    )
    if keep > n * chains:
        raise ValueError("draws_per_emulator exceeds the available samples")
    workers = min(positive_int(parallel_draws, "parallel_draws"), len(draws))
    if not isinstance(marginal_discrepancy, (bool, np.bool_)):
        raise TypeError("marginal_discrepancy must be boolean")
    model = _model(marginal_discrepancy)

    def fit_one(draw):
        data = _stan_data(prepared, draw, z, U, locations, m0, M0, n0, d0, discount)
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(draw)]))
        params = (chains, n, warm, init, mode_starts, seed, keep, marginal_discrepancy)
        checkpoint = None
        if checkpoint_dir is not None:
            checkpoint = _checkpoint_path(checkpoint_dir, model, draw, data, params)
            if checkpoint.exists():
                try:
                    with np.load(checkpoint, allow_pickle=False) as saved:
                        part = {key: saved[key] for key in saved if key != "diagnostic"}
                        return part, json.loads(saved["diagnostic"].item())
                except (BadZipFile, ValueError, KeyError, EOFError):
                    # Replace an unreadable checkpoint only after a successful refit.
                    pass
        starts = _starts(
            model, data, chains, init, mode_starts, marginal_discrepancy, rng
        )
        fit = model.sample(
            data=data,
            chains=chains,
            parallel_chains=1 if workers > 1 else chains,
            iter_sampling=n,
            iter_warmup=warm,
            inits=starts,
            seed=int(rng.integers(1, 2**31)),
            show_progress=False,
            adapt_engaged=bool(warm),
            adapt_delta=0.95 if warm else None,
            step_size=None if warm else 0.001,
            max_treedepth=12,
            sig_figs=17,
        )
        selected = rng.choice(n * chains, keep, replace=False)

        def extract(name):
            return fit.stan_variable(name)[selected]

        eta, tau, mu = extract("eta"), extract("tau2"), extract("mu")
        base_cov, factors = extract("Sigma"), extract("design_variance")
        states = (
            np.zeros((keep, em.times + 1, k)) if marginal_discrepancy else extract("u")
        )
        y = np.zeros_like(mu)
        for i in range(keep):
            field_cov = (
                base_cov[i] + factors[i, :, None, None] * data["design_covariance"]
            )
            if marginal_discrepancy:
                states[i] = _recover_states(
                    mu[i],
                    field_cov,
                    tau[i],
                    z,
                    U[np.ix_(locations, locations)],
                    m0,
                    M0,
                    rng,
                )
            for t, prior in enumerate(field_cov):
                noise_var = tau[i, t + 1]
                gain = solve_chol(
                    np.linalg.cholesky(prior + noise_var * np.eye(k)), prior
                ).T
                mean = mu[i, t] + gain @ (z[t] - states[i, t + 1] - mu[i, t])
                y[i, t] = _normal(mean, noise_var * gain, rng)
        z_rep = y + states[:, 1:] + rng.normal(size=y.shape) * np.sqrt(tau[:, 1:, None])
        part = {
            "eta": eta,
            "tau2": tau[:, 1:],
            "tau2_0": tau[:, 0],
            "u": states[:, 1:],
            "u0": states[:, 0],
            "y": y,
            "z_rep": z_rep,
            "emulator_draw": np.full(keep, draw),
            "chain": selected // n + 1,
            "iteration": selected % n + 1,
        }
        methods = fit.method_variables()
        diag = {
            "emulator_draw": int(draw),
            "divergences": int(methods["divergent__"].sum()),
            "max_treedepth_hits": int(np.sum(methods["treedepth__"] >= 12)),
        }
        if n >= 4 and chains >= 2:
            summary = fit.summary()
            cols = [
                c for c in ("R_hat", "ESS_bulk", "ESS_tail", "N_Eff") if c in summary
            ]
            rows = [f"eta[{j + 1}]" for j in prepared.active] + [
                f"tau2[{t + 1}]" for t in range(em.times + 1)
            ]
            diag["parameters"] = summary.loc[rows, cols].to_dict(orient="index")
        if checkpoint is not None:
            _save_checkpoint(checkpoint, part, diag)
        return part, diag

    if workers == 1:
        results = [fit_one(draw) for draw in draws]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(fit_one, draws))
    parts, diagnostics = zip(*results)
    pooled = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    return CalibrationFit(
        **pooled,
        diagnostics=list(diagnostics),
        prepared=prepared,
        locations=locations,
        U=U,
    )


def _checkpoint_path(directory, model, draw, data, params):
    digest = hashlib.sha256(
        repr(("spdbl-calibration-1", model.exe_file, params)).encode()
    )
    for key, value in sorted(data.items()):
        a = np.asarray(value)
        digest.update(repr((key, a.shape, a.dtype.str)).encode())
        digest.update(a.tobytes())
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"draw-{draw}-{digest.hexdigest()}.npz"


def _save_checkpoint(path, part, diagnostic):
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        output = Path(directory) / path.name
        np.savez_compressed(output, **part, diagnostic=json.dumps(diagnostic))
        os.replace(output, path)
