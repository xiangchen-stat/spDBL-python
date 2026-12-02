# SPDX-License-Identifier: MIT
"""Compare native prediction and the CmdStan calibration target using fixed R draws."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from spdbl import emulator_learn, load_calibration
from spdbl.calibration import _model, _stan_data


def compare(directory):
    script = Path(__file__).with_name("listing1_reference.R")
    subprocess.run(["Rscript", "--vanilla", str(script), str(directory)], check=True)

    def read(name):
        return np.fromfile(directory / name, dtype="<f8")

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
    m, e, p, c = cal.posterior.theta.shape
    cal.posterior.theta = (
        read("theta").reshape(p, c, m, e, order="F").transpose(2, 3, 0, 1)
    )
    cal.posterior.covariance = read("sigma2")
    inputs, truth = d["x_test"], d["y_test"]
    times, runs, sites = truth.shape
    pred = cal.predict(inputs, level=0.95)
    known = em.predict_mean_draws(inputs, cal.posterior, responses=truth).mean(axis=0)
    rmse = np.sqrt(np.mean((known - truth) ** 2, axis=(0, 2)))
    report = {
        "r_package": "1.2.1",
        "shared_emulator_draws": m,
        "held_out_field_values": int(truth.size),
        "max_abs_known_design_rmse_difference": float(
            np.max(np.abs(rmse - read("known_rmse")))
        ),
    }
    for name in ("mean", "sd"):
        reference = read(name).reshape(times, sites, runs).transpose(0, 2, 1)
        diff = getattr(pred, name) - reference
        report[f"max_abs_offline_{name}_difference"] = float(np.max(np.abs(diff)))
        report[f"rms_offline_{name}_difference"] = float(np.sqrt(np.mean(diff**2)))
    z = d["z"]
    data = _stan_data(
        cal,
        0,
        z,
        d["U"],
        d["locations"],
        d["m0"],
        d["M0"],
        float(d["n0"].item()),
        float(d["d0"].item()),
        float(d["discount"].item()),
    )
    model = _model(True)
    values = []
    for unit in read("unit_inputs").reshape(2, -1, order="F"):
        point = {"eta_unit": unit, "precision": np.full(times + 1, 15.0)}
        lp = model.log_prob(data=data, params=point, jacobian=False, sig_figs=17)
        values.append(float(lp["lp__"].iloc[0]))
    report["r_log_density_change"] = float(np.diff(read("log_density")).item())
    report["python_log_density_change"] = values[1] - values[0]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = json.dumps(compare(Path(tmp)), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
    print(result)
