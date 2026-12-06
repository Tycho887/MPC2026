"""Part 12.2 — simulate the six-state continuous-discrete EKF."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.CDEKF import CDEKF
from common.nonlinear_four_tank import FourTankModel
from problem12.experiment import RESULTS, TRUE_PARAMETERS, estimate, simulate


def main():
    seed = 2026
    model = FourTankModel()
    data = simulate(model, 180, seed)
    result = estimate(CDEKF(model), data, TRUE_PARAMETERS)
    levels = np.asarray(model.levels(data.x[:4]))
    estimated = np.asarray(model.levels(result.posterior[:4]))
    level_rmse = np.sqrt(np.mean((levels - estimated)**2, axis=1))
    flow_rmse = np.sqrt(np.mean((data.x[4:] - result.posterior[4:])**2, axis=1))

    fig, axes = plt.subplots(3, 2, figsize=(10, 7), sharex=True, layout="constrained")
    for i, ax in enumerate(axes.flat):
        if i < 4:
            if i < 2:
                ax.plot(data.t, data.y[i], ".", color="0.7", ms=2, label="Measured")
            ax.plot(data.t, levels[i], label="True")
            ax.plot(data.t, estimated[i], "--", label="CD-EKF")
            ax.set_ylabel(f"h{i + 1} [cm]")
        else:
            ax.plot(data.t, data.x[i], label="True")
            ax.plot(data.t, result.posterior[i], "--", label="CD-EKF")
            ax.set_ylabel(f"F{i - 1} [cm³/s]")
            ax.set_xlabel("Time [s]")
    axes[0, 0].legend()
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / "part2.png", dpi=200)
    plt.close(fig)
    np.savez_compressed(RESULTS / "part2.npz", seed=seed, t=data.t, u=data.u,
                        x=data.x, y=data.y, posterior=result.posterior,
                        covariance=result.covariance, predicted_y=result.predicted_y,
                        innovation=result.innovation, parameters=TRUE_PARAMETERS,
                        level_rmse=level_rmse, flow_rmse=flow_rmse)
    print("Level RMSE [cm]", level_rmse)
    print("Inflow RMSE [cm³/s]", flow_rmse)


if __name__ == "__main__":
    main()
