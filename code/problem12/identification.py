"""Prediction-error identification from two noisy lower-level measurements."""
from dataclasses import dataclass

import casadi as ca
import numpy as np
from scipy.optimize import minimize

from common.CDEKF import CDEKF

NAMES = ("a1", "a2", "a3", "a4", "gamma1", "gamma2", "sigma_flow", "sigma_y")
UNITS = ("cm²",)*4 + ("1", "1", "cm³/√s", "cm")


@dataclass
class Record:
    u: np.ndarray
    y: np.ndarray
    mass: np.ndarray     # hidden MATLAB truth for evaluation


def record(engine, cfg, u0, seed, intervals):
    import matlab

    rng = np.random.default_rng(seed)
    u = np.empty((2, intervals))
    minimum, maximum = cfg["hold_intervals"]
    for i, amplitude in enumerate(cfg["excitation_amplitude"]):
        start = 0
        while start < intervals:
            stop = start + rng.integers(minimum, maximum + 1)
            u[i, start:stop] = u0[i] + rng.uniform(-amplitude, amplitude)
            start = stop
    data = engine.identificationRecord(matlab.double(u), float(seed))
    return Record(u, np.asarray(data["y"]), np.asarray(data["x"]))


def prior(model, u0, d0, parameters):
    mass = np.asarray(model.equilibrium(u0, d0, parameters[:6])).ravel()
    return np.r_[mass, d0]


def likelihood(model, ekf, u, y, u0, d0):
    """Differentiate the accumulated EKF innovation likelihood in log parameters."""
    theta = ca.SX.sym("theta", 8)
    state = ca.SX.sym("moments", 42)
    pump, obs = ca.SX.sym("u", 2), ca.SX.sym("y", 2)
    x, P = state[:6], ca.reshape(state[6:], 6, 6)
    xp, Pp = ekf.time_update(x, P, pump, theta[:6], theta[6])
    xf, Pf, _, nll = ekf.measurement_update(xp, (Pp + Pp.T)/2, obs, theta[7])
    step = ca.Function("innovation_step", [state, theta, pump, obs],
                       [ca.vertcat(xf, ca.vec(Pf)), nll])
    log_theta = ca.MX.sym("log_theta", 8)
    parameters = ca.exp(log_theta)
    # The preparation protocol sets equilibrium at known pump and mean flows.
    # Its mass is recomputed for each candidate. Its conditional covariance is zero.
    x0 = ca.vertcat(model.equilibrium(u0, d0, parameters[:6]), d0)
    P0 = ca.DM.zeros(6, 6)
    _, _, _, first = ekf.measurement_update(x0, P0, y[:, 0], parameters[7])
    _, terms = step.mapaccum(u.shape[1])(ca.vertcat(x0, ca.vec(P0)), parameters, u, y[:, 1:])
    loss = first + ca.sum2(terms)
    return ca.Function("training_nll", [log_theta], [loss, ca.gradient(loss, log_theta)])


def identify(model, train, validation, truth, starts, u0, d0):
    # Fixed known mean inflows during PEM. Only upper masses receive diffusion.
    ekf = CDEKF(model, bias_diffusion=0.0)
    evaluate = likelihood(model, ekf, train.u, train.y, u0, d0)

    def objective(log_theta):
        loss, gradient = evaluate(log_theta)
        return float(loss), np.asarray(gradient).ravel()

    # Logs keep every parameter positive. Only the pump splits have a physical upper limit.
    bounds = [(None, None)]*4 + [(None, np.log(np.nextafter(1.0, 0.0)))]*2 + [(None, None)]*2
    starts = np.asarray(starts, dtype=float)
    fits, losses = [], []
    for initial in starts:
        result = minimize(objective, np.log(initial), jac=True, bounds=bounds, method="L-BFGS-B",
                          options={"ftol": 1e-13, "gtol": 1e-5, "maxiter": 350, "maxls": 40})
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f"PEM failed for {initial}: {result.message}")
        fits.append(np.exp(result.x))
        losses.append(result.fun)
        print(f"Training NLL {result.fun:.3f} from start {len(losses)}", flush=True)
    fits, losses = np.asarray(fits), np.asarray(losses)
    fitted = fits[losses.argmin()]

    # Near-optimal alternative fits and the observed curvature expose flat directions.
    similar = fits[losses - losses.min() < 1.92]
    weak = np.max(np.abs(similar/fitted - 1), axis=0) > 0.10
    log_fit = np.log(fitted)
    eps = 1e-4
    hessian = np.column_stack([(objective(log_fit + delta)[1] - objective(log_fit - delta)[1])/(2*eps)
                               for delta in eps*np.eye(8)])
    hessian = (hessian + hessian.T)/2
    if np.linalg.eigvalsh(hessian).min() > 0:
        log_se = np.sqrt(np.diag(np.linalg.inv(hessian)))
        weak |= 1.96*log_se > np.log(1.5)
    else:
        log_se = np.full(8, np.nan)
        weak |= True
    weak[4:6] |= np.isclose(fitted[4:6], 1)

    archive = dict(parameter_names=NAMES, parameter_units=UNITS, true_parameters=truth,
                   fitted_parameters=fitted, starting_points=starts, multistart_fits=fits,
                   train_nll=losses, log_parameter_se=log_se, weak_identification=weak,
                   train_y=train.y, train_u=train.u, validation_y=validation.y,
                   validation_u=validation.u, validation_mass=validation.mass)
    for key, params in (("true", truth), ("fitted", fitted)):
        run = ekf.run(validation.u, validation.y, prior(model, u0, d0, params),
                      np.zeros((6, 6)), params[:6], *params[6:])
        archive[key+"_prior_y"] = run.predicted_y
        archive[key+"_innovation"] = run.innovation
        archive[key+"_posterior"] = run.posterior
        archive[key+"_prediction_rmse"] = np.sqrt(np.mean(run.innovation**2, axis=1))
        archive[key+"_mean_nll"] = run.nll.mean()
    return archive
