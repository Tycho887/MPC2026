"""Check the saved Problem 11 sinusoidal record against its configured scenario."""
import argparse
from pathlib import Path
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from common.mpc_experiment import Experiment
from problem11.oscillations import reference_deviation


def main(results):
    exp = Experiment()
    with np.load(results/"oscillations.npz") as archive:
        data = dict(archive)
    assert set(data) >= {"t", "reference", "linear_sde", "nonlinear_sde"}
    t = data["t"]
    samples = len(t)
    assert t.ndim == 1 and samples > 1
    np.testing.assert_array_equal(t, exp.t)
    assert data["reference"].shape == (2, samples)
    np.testing.assert_allclose(data["reference"], reference_deviation(exp), atol=1e-12)
    controllers = sum(key.startswith("exp_") for key in exp.settings["problem_11"])
    for plant in ("linear_sde", "nonlinear_sde"):
        values = data[plant]
        assert values.shape == (controllers, 2, samples)
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values[:, :, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(data["linear_sde"][:, :, 0],
                               data["nonlinear_sde"][:, :, 0], atol=1e-12)
    print("Sinusoidal reference, array shapes, finite trajectories, and paired initial states passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=CODE/"problem11"/"results")
    args = parser.parse_args()
    main(args.results)
