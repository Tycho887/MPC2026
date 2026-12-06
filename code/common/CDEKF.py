"""Continuous-discrete EKF for [m1, m2, m3, m4, F3, F4] in physical units."""
from dataclasses import dataclass

import casadi as ca
import numpy as np
from scipy.linalg import cho_solve

from common.nonlinear_four_tank import FourTankModel, rk4


@dataclass
class FilterResult:
    posterior: np.ndarray         # (6, samples), measurement-corrected state
    covariance: np.ndarray        # (samples, 6, 6), posterior covariance
    predicted_y: np.ndarray       # (2, samples), prior to each correction
    innovation: np.ndarray        # (2, samples), measured minus predicted
    nll: np.ndarray               # per-sample Gaussian negative log likelihood


class CDEKF:
    def __init__(self, model: FourTankModel):
        x = ca.SX.sym("state", 6)
        P = ca.SX.sym("covariance", 6, 6)
        u = ca.SX.sym("pump", 2)
        a = ca.SX.sym("outlet_area", 4)
        sigma_d = ca.SX.sym("flow_diffusion")
        y = model.measurement(x[:4])
        self.C = np.asarray(ca.DM(ca.jacobian(y, x)))

        # The unmeasured upper inflows are independent Brownian random walks.
        dx = ca.vertcat(model.drift(x[:4], u, x[4:], a), ca.SX.zeros(2))
        dm_dx, _, dm_dd = model.jacobian(x[:4], u, x[4:], a)
        F = ca.vertcat(ca.horzcat(dm_dx, dm_dd), ca.SX.zeros(2, 6))
        diffusion = ca.diagcat(ca.SX.zeros(4, 4), sigma_d**2 * ca.SX.eye(2))
        dP = F @ P + P @ F.T + diffusion
        joint = ca.vertcat(x, ca.vec(P))
        rates = ca.Function("moment_rates", [joint, u, a, sigma_d],
                            [ca.vertcat(dx, ca.vec(dP))])
        next_joint = rk4(lambda v: rates(v, u, a, sigma_d), joint,
                         model.Ts, model.substeps)
        self._predict = ca.Function("predict_moments", [x, P, u, a, sigma_d],
                                    [next_joint[:6], ca.reshape(next_joint[6:], 6, 6)])

    def predict(self, x, P, u, outlet_areas, sigma_d):
        """Advance the corrected mean and covariance by one held-input interval."""
        xp, Pp = self._predict(x, P, u, outlet_areas, sigma_d)
        Pp = np.asarray(Pp)
        return np.asarray(xp).ravel(), (Pp + Pp.T) / 2

    def correct(self, x, P, y, sigma_y):
        """Correct a prior with the two measured lower levels (cm)."""
        x = np.asarray(x, dtype=float).reshape(6)
        y = np.asarray(y, dtype=float).reshape(2)
        R = sigma_y**2 * np.eye(2)
        innovation = y - self.C @ x
        CP = self.C @ P
        L = np.linalg.cholesky(CP @ self.C.T + R)
        K = cho_solve((L, True), CP).T
        whitened = np.linalg.solve(L, innovation)
        nll = np.log(2 * np.pi) + np.log(L.diagonal()).sum() + whitened @ whitened / 2
        I_KC = np.eye(6) - K @ self.C
        Pf = I_KC @ P @ I_KC.T + K @ R @ K.T
        return x + K @ innovation, (Pf + Pf.T) / 2, innovation, nll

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
