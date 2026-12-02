# SPDX-License-Identifier: MIT
"""Reproduce the emulation, calibration and field recovery workflow in Listing 1."""

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import cmdstanpy
import numpy as np

from spdbl import emulator_learn, load_calibration


def run(profile, workers, checkpoint_dir):
    start = time.perf_counter()
    d = load_calibration()
    em = emulator_learn(
        d["x_train"],
        d["y_train"],
        d["nx"],
        d["ny"],
        covariance="sigma2R",
        episode_window=2,
    )
    cal = em.prepare(d["lower"], d["upper"], n_draws=20, seed=1)
    known = em.predict_mean_draws(
        d["x_test"], cal.posterior, responses=d["y_test"]
    ).mean(axis=0)
    offline = cal.predict(d["x_test"], level=0.95)
    truth = d["y_test"]
    validation = {
        "rmse_known_design_by_run": np.sqrt(
            np.mean((known - truth) ** 2, axis=(0, 2))
        ).tolist(),
        "rmse_offline_design_by_run": np.sqrt(
            np.mean((offline.mean - truth) ** 2, axis=(0, 2))
        ).tolist(),
        "offline_rmse": float(np.sqrt(np.mean((offline.mean - truth) ** 2))),
        "offline_95pct_coverage": float(
            np.mean((offline.lower <= truth) & (truth <= offline.upper))
        ),
    }
    prepared_at = time.perf_counter()
    full = profile == "manuscript"
    iterations = 1000 if full else 100
    draws = list(range(20)) if full else [0]
    settings = {
        "draws": draws,
        "chains": 4,
        "iter_warmup": iterations,
        "iter_sampling": iterations,
        "draws_per_emulator": 200,
        "seed": 1,
        "mode_starts": 20,
        "parallel_draws": min(workers, len(draws)),
    }
    fit = cal.fit(
        d["z"],
        d["U"],
        locations=d["locations"],
        checkpoint_dir=checkpoint_dir,
        **settings,
    )
    fields = fit.predict()
    shape = (len(draws) * settings["draws_per_emulator"], *d["z"].shape)
    for values in (fields.y, fields.u, fields.z):
        if values.shape != shape or not np.isfinite(values).all():
            raise RuntimeError(
                "Recovered fields have unexpected dimensions or nonfinite values"
            )
    np.testing.assert_array_equal(
        np.unique(fit.emulator_draw, return_counts=True)[1],
        np.full(len(draws), settings["draws_per_emulator"]),
    )
    summary = fit.summary()
    diagnostics = [
        row for draw in fit.diagnostics for row in draw["parameters"].values()
    ]
    finished = time.perf_counter()
    package = files("spdbl")
    sources = sorted(
        (x for x in package.iterdir() if x.name.endswith(".py")), key=lambda x: x.name
    )
    source_hash = hashlib.sha256()
    for item in [*sources, package.joinpath("stan", "calibration_marginal.stan")]:
        source_hash.update(item.name.encode() + b"\0" + item.read_bytes())
    return {
        "profile": profile,
        "dataset": {
            "training_runs": len(d["x_train"]),
            "validation_runs": len(d["x_test"]),
            "observed_sites": d["z"].shape[1],
            "time_steps": d["z"].shape[0],
        },
        "settings": settings,
        "emulator_draws_prepared": 20,
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir is not None else None,
        "seconds": {
            "prepare_and_validate": prepared_at - start,
            "calibrate_and_recover": finished - prepared_at,
        },
        "validation": validation,
        "retained_samples": len(fit.eta),
        "field_shape": list(shape),
        "parameter_order": ["eta1", "eta2", "alpha1", "alpha2", "alpha3"],
        "parameters": {k: v.tolist() for k, v in summary.items()},
        "diagnostics": {
            "divergences": sum(item["divergences"] for item in fit.diagnostics),
            "treedepth_hits": sum(
                item["max_treedepth_hits"] for item in fit.diagnostics
            ),
            "max_rhat": max(row["R_hat"] for row in diagnostics),
            "min_bulk_ess": min(row["ESS_bulk"] for row in diagnostics),
            "min_tail_ess": min(row["ESS_tail"] for row in diagnostics),
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            **{
                name: version(name) for name in ("spdbl", "numpy", "scipy", "cmdstanpy")
            },
            "cmdstan": ".".join(map(str, cmdstanpy.cmdstan_version())),
            "implementation_sha256": source_hash.hexdigest(),
            "dataset_sha256": hashlib.sha256(
                package.joinpath("data", "calibration.npz").read_bytes()
            ).hexdigest(),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("pilot", "manuscript"), default="pilot")
    parser.add_argument(
        "--workers", type=int, default=1, help="Concurrent emulator-conditional fits"
    )
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--output", type=Path, help="Save the JSON report here")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    report = json.dumps(
        run(args.profile, args.workers, args.checkpoint_dir), indent=2, allow_nan=False
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")
    print(report)
