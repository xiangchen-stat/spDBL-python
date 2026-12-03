"""Regenerate bundled NumPy data from the reference checkout (requires rdata)."""

from pathlib import Path

import numpy as np
import rdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/spdbl/data"


def load(name):
    return rdata.read_rda(ROOT / f"spDBL/data/{name}.rda")[name]


if __name__ == "__main__":
    d = load("dt_emulation")
    np.savez_compressed(
        DATA / "emulation.npz",
        nx=10,
        ny=10,
        x_train=d["pde_para_train"],
        x_test=d["pde_para_test"],
        y_train=np.stack(list(d["dt_pde_train"].values())),
        y_test=np.stack(list(d["dt_pde_test"].values())),
    )
    d = load("dt_calibration")
    field = dict(d["field"])
    field["locations"] = np.asarray(field["locations"]) - 1
    np.savez_compressed(
        DATA / "calibration.npz",
        nx=int(d["Nx"][0]),
        ny=int(d["Ny"][0]),
        x_train=d["training"]["input"],
        y_train=np.stack(d["training"]["responses"]),
        x_test=d["validation"]["input"],
        y_test=np.stack(d["validation"]["responses"]),
        lower=d["lower"],
        upper=d["upper"],
        time=d["time"],
        true_eta=d["truth"]["eta"],
        **field,
    )
    np.savez_compressed(
        ROOT / "vignettes/data/calibration-truth.npz",
        time=d["time"],
        tau2=d["truth"]["tau2"],
        u=d["truth"]["u"],
    )
