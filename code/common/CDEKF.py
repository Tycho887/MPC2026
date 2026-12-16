"""Continuous-discrete EKF for [m1, m2, m3, m4, F3, F4] in physical units."""
from dataclasses import dataclass

import casadi as ca
import numpy as np

from common.nonlinear_four_tank import FourTankModel, rk4


@dataclass
class FilterResult:
    posterior: np.ndarray         # (6, samples), measurement-corrected state
    covariance: np.ndarray        # (samples, 6, 6), posterior covariance
    predicted_y: np.ndarray       # (2, samples), prior to each correction
    innovation: np.ndarray        # (2, samples), measured minus predicted
    nll: np.ndarray               # per-sample Gaussian negative log likelihood


class CDEKF:
    def __init__(self, model: FourTankModel, *, bias_diffusion=None):
        """For a mass SDE, supply the independent mean-inflow walk in flow/sqrt(s).

        With no bias_diffusion, sigma_d drives the two inflow states directly;
        otherwise it drives upper-tank mass and bias_diffusion drives mean inflow.
        """
        x = ca.SX.sym("state", 6)
        P = ca.SX.sym("covariance", 6, 6)
        u = ca.SX.sym("pump", 2)
        a = ca.SX.sym("hydraulic", model.drift.size1_in(3))
        sigma_d = ca.SX.sym("flow_diffusion")
        y = model.measurement(x[:4])
        self.C = np.asarray(ca.DM(ca.jacobian(y, x)))

        dx = ca.vertcat(model.drift(x[:4], u, x[4:], a), ca.SX.zeros(2))
        dm_dx, _, dm_dd = model.jacobian(x[:4], u, x[4:], a)
        F = ca.vertcat(ca.horzcat(dm_dx, dm_dd), ca.SX.zeros(2, 6))
        if bias_diffusion is None:
            diffusion = ca.diagcat(ca.SX.zeros(4, 4), sigma_d**2 * ca.SX.eye(2))
        else:
            diffusion = ca.diagcat(ca.SX.zeros(2, 2), (model.rho*sigma_d)**2 * ca.SX.eye(2),
                                   bias_diffusion**2 * ca.SX.eye(2))
        dP = F @ P + P @ F.T + diffusion
        joint = ca.vertcat(x, ca.vec(P))
        rates = ca.Function("moment_rates", [joint, u, a, sigma_d],
                            [ca.vertcat(dx, ca.vec(dP))])
        next_joint = rk4(lambda v: rates(v, u, a, sigma_d), joint,
                         model.Ts, model.substeps)
        self.time_update = ca.Function("predict_moments", [x, P, u, a, sigma_d],
                                    [next_joint[:6], ca.reshape(next_joint[6:], 6, 6)])
        measured = ca.SX.sym("measured", 2)
        sigma_y = ca.SX.sym("sensor_sd")
        innovation = measured - y
        R = sigma_y**2 * ca.SX.eye(2)
        CP = self.C @ P
        upper = ca.chol(CP @ self.C.T + R)
        K = ca.solve(upper, ca.solve(upper.T, CP)).T
        whitened = ca.solve(upper.T, innovation)
        nll = np.log(2*np.pi) + ca.sum1(ca.log(ca.diag(upper))) + ca.sumsqr(whitened)/2
        I_KC = ca.SX.eye(6) - K @ self.C
        Pf = I_KC @ P @ I_KC.T + K @ R @ K.T
        self.measurement_update = ca.Function("correct_moments", [x, P, measured, sigma_y],
                                              [x + K @ innovation, (Pf + Pf.T)/2, innovation, nll])

    def predict(self, x, P, u, outlet_areas, sigma_d):
        """Advance the corrected mean and covariance by one held-input interval."""
        xp, Pp = self.time_update(x, P, u, outlet_areas, sigma_d)
        Pp = np.asarray(Pp)
        return np.asarray(xp).ravel(), (Pp + Pp.T) / 2

    def correct(self, x, P, y, sigma_y):
        """Correct a prior with the two measured lower levels (cm)."""
        xf, Pf, innovation, nll = self.measurement_update(x, P, y, sigma_y)
        if not np.isfinite(float(nll)):
            raise np.linalg.LinAlgError("Invalid innovation covariance or residual")
        return np.asarray(xf).ravel(), np.asarray(Pf), np.asarray(innovation).ravel(), float(nll)

    def run(self, u, y, x0, P0, outlet_areas, sigma_d, sigma_y):
        """Filter T held inputs (2,T) and T+1 measurements (2,T+1)."""
        u, y = np.asarray(u, dtype=float), np.asarray(y, dtype=float)
        if u.ndim != 2 or u.shape[0] != 2 or y.shape != (2, u.shape[1] + 1):
            raise ValueError("Expected inputs (2,T) and measurements (2,T+1)")
        samples = y.shape[1]
        estimates = np.empty((6, samples))
        covariances = np.empty((samples, 6, 6))
        predictions = np.empty_like(y, dtype=float)
        innovations = np.empty_like(predictions)
        nll = np.empty(samples)
        x, P = np.asarray(x0, dtype=float).reshape(6), np.asarray(P0, dtype=float)
        for k in range(samples):
            predictions[:, k] = self.C @ x
            x, P, innovations[:, k], nll[k] = self.correct(x, P, y[:, k], sigma_y)
            estimates[:, k], covariances[k] = x, P
            if k < u.shape[1]:
                x, P = self.predict(x, P, u[:, k], outlet_areas, sigma_d)
        return FilterResult(estimates, covariances, predictions, innovations, nll)
