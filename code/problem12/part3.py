"""Part 12.3 — fit outlet areas and noise levels by one-step prediction error."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.CDEKF import CDEKF
from common.nonlinear_four_tank import FourTankModel
from problem12.experiment import RESULTS, TRUE_PARAMETERS, estimate, simulate


def main():
    model = FourTankModel()
    ekf = CDEKF(model)
    train_seed, val_seed = 45, 99
    train = simulate(model, 400, train_seed)
    validation = simulate(model, 200, val_seed)
    initial = np.array([0.95, 1.50, 0.90, 1.55, 0.80, 0.45])
    # Omit the two startup innovations in both training and validation scores.
    burn = 2

    def objective(log_parameters):
        # A trial far from the data can leave the EKF's local validity region.
        # Reject that trial and let the line search backtrack.
        try:
            with np.errstate(over="raise", invalid="raise"):
                fit = estimate(ekf, train, np.exp(log_parameters))
                return fit.nll[burn:].sum()
        except (np.linalg.LinAlgError, FloatingPointError):
            return 1e12

    bounds = np.log([(0.3, 4.0)] * 4 + [(0.01, 5.0), (0.01, 3.0)])
    start_nll = objective(np.log(initial))
    result = minimize(objective, np.log(initial), bounds=bounds, method="L-BFGS-B",
                      options={"ftol": 1e-10, "maxiter": 120})
    if not result.success:
        raise RuntimeError(f"Prediction-error fit failed: {result.message}")
    fitted = np.exp(result.x)
    nominal = estimate(ekf, validation, TRUE_PARAMETERS)
    identified = estimate(ekf, validation, fitted)
    rmse = np.stack([np.sqrt(np.mean(run.innovation[:, burn:]**2, axis=1))
                     for run in (nominal, identified)])

    print("Parameter       True       Fitted      Error [%]")
    for name, true, fit in zip(("a1", "a2", "a3", "a4", "sigma_d", "sigma_y"),
                               TRUE_PARAMETERS, fitted):
        print(f"{name:9} {true:10.4f} {fit:12.4f} {100 * (fit / true - 1):13.2f}")
    print(f"Training NLL: {start_nll:.3f} -> {result.fun:.3f}")
    print("Validation prediction RMSE [cm], true / fitted:", rmse, sep="\n")

    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, layout="constrained")
    for i in range(2):
        ax, residual_ax = axes[i]
        ax.plot(validation.t, validation.y[i], ".", color="0.7", ms=3, label="Measured")
        ax.plot(validation.t, nominal.predicted_y[i], label="True model")
        ax.plot(validation.t, identified.predicted_y[i], "--", label="Fitted model")
        ax.set_ylabel(f"h{i + 1} [cm]")
        residual_ax.plot(validation.t, identified.predicted_y[i] - nominal.predicted_y[i])
        residual_ax.set_ylabel(f"Fitted − true h{i + 1} prediction [cm]")
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / "part3.png", dpi=200)
    plt.close(fig)
    np.savez_compressed(RESULTS / "part3.npz", true_parameters=TRUE_PARAMETERS,
                        initial_parameters=initial, fitted_parameters=fitted,
                        train_seed=train_seed, validation_seed=val_seed, burn_in=burn,
                        train_initial_nll=start_nll, train_fitted_nll=result.fun,
                        t=validation.t, u=validation.u, y=validation.y,
                        true_prior_y=nominal.predicted_y, fitted_prior_y=identified.predicted_y,
                        true_innovation=nominal.innovation, fitted_innovation=identified.innovation,
                        true_rmse=rmse[0], fitted_rmse=rmse[1])


if __name__ == "__main__":
    main()
