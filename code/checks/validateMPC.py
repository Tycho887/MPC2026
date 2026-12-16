"""Synthetic numerical checks for the shared linear MPC and Kalman filter."""
from pathlib import Path
import sys
from typing import Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.MPC import (InputConstraints, MPCController, NormalForm, RegulatorSpec,
                        SoftOutputConstraint, StationaryKalmanFilter, build_prediction,
                        i0_matrix, lambda_matrix)


class LinearPlant:
    """Small stochastic linear plant used only by this validation script."""

    def __init__(self, model: NormalForm, x0: Optional[np.ndarray] = None,
                 seed: Optional[int] = 0, bias: Optional[np.ndarray] = None):
        self.model = model
        self.rng = np.random.default_rng(seed)
        self.x = model.x_s.copy() if x0 is None else np.asarray(x0, dtype=float).reshape(model.nx).copy()
        self.bias = (np.zeros(model.nw) if bias is None
                     else np.asarray(bias, dtype=float).reshape(model.nw))
        Rww = np.zeros((model.nw, model.nw)) if model.Rww is None else model.Rww
        Rvv = np.zeros((model.ny, model.ny)) if model.Rvv is None else model.Rvv
        Rwv = np.zeros((model.nw, model.ny)) if model.Rwv is None else model.Rwv
        self._cov = np.block([[Rww, Rwv], [Rwv.T, Rvv]])
        self._zero_noise = np.zeros(model.nw + model.ny)

    def _sample_noise(self) -> Tuple[np.ndarray, np.ndarray]:
        if np.all(self._cov == 0.0):
            return np.zeros(self.model.nw), np.zeros(self.model.ny)
        wv = self.rng.multivariate_normal(self._zero_noise, self._cov)
        return wv[:self.model.nw], wv[self.model.nw:]

    def measure(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return the noisy measurement and true controlled output at the current state."""
        _, v = self._sample_noise()
        deviation = self.x - self.model.x_s
        return (self.model.y_s + self.model.Cy @ deviation + v,
                self.model.z_s + self.model.Cz @ deviation)

    def step(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Advance one held-input interval and return the next measurement and output."""
        w, v = self._sample_noise()
        deviation = self.x - self.model.x_s
        input_deviation = np.asarray(u, dtype=float).reshape(self.model.nu) - self.model.u_s
        next_deviation = (self.model.A @ deviation + self.model.B @ input_deviation
                          + self.model.G @ (w + self.bias))
        self.x = self.model.x_s + next_deviation
        return (self.model.y_s + self.model.Cy @ next_deviation + v,
                self.model.z_s + self.model.Cz @ next_deviation)


def synthetic_model() -> NormalForm:
    return NormalForm(
        A=np.array([[0.9, 0.2], [0.0, 0.8]]),
        B=np.array([[0.0], [1.0]]),
        Cy=np.array([[1.0, 0.0]]),
        Cz=np.array([[1.0, 0.0]]),
        G=np.array([[0.1], [0.1]]),
        Rww=np.array([[0.05]]),
        Rvv=np.array([[0.02]]),
        Rwv=np.array([[0.0]]),
    )


def check_prediction(model: NormalForm):
    N = 6
    phi_x, phi_w, gamma = build_prediction(model.A, model.B, model.G, model.Cz, N)
    rng = np.random.default_rng(801)
    x, w = rng.normal(size=2), rng.normal(size=1)
    U = rng.normal(size=N)
    expected = []
    state = x.copy()
    for j, u in enumerate(U):
        disturbance = w if j == 0 else np.zeros_like(w)
        state = model.A @ state + model.B @ [u] + model.G @ disturbance
        expected.append(model.Cz @ state)
    np.testing.assert_allclose(phi_x @ x + phi_w @ w + gamma @ U, np.concatenate(expected), atol=1e-12)

    moves = lambda_matrix(1, N) @ U - i0_matrix(1, N) @ [0.3]
    np.testing.assert_allclose(moves, np.diff(np.r_[0.3, U]), atol=1e-12)


def check_filter_and_unconstrained(model: NormalForm):
    spec = RegulatorSpec(N=10, Wz=np.array([[10.0]]), Wu=np.array([[0.1]]),
                         Wdu=np.array([[0.5]]))
    controller = MPCController(model, spec, x0=np.zeros(2))
    measurement = np.array([0.2])
    expected_state = controller.kf.x_pred + controller.kf.K_fx @ (measurement - controller.kf.y_pred)
    actual_state, _ = controller.correct(measurement)
    np.testing.assert_allclose(actual_state, expected_state, atol=1e-12)

    reference = np.full(spec.N, 0.5)
    solution = controller.regulator.solve(x_hat=controller.kf.x_hat, w_hat=controller.kf.w_hat,
                                         u_prev=np.zeros(1), R_k=reference)
    expected_U = np.linalg.solve(controller.regulator.qp.H, -controller.regulator.qp.g)
    np.testing.assert_allclose(solution.U, expected_U, atol=1e-9)
    np.testing.assert_allclose(solution.Z, controller.regulator.Phi_x @ controller.kf.x_hat
                               + controller.regulator.Phi_w @ controller.kf.w_hat
                               + controller.regulator.Gamma @ solution.U, atol=1e-10)

    innovation_model = NormalForm(
        A=model.A, B=model.B, Cy=model.Cy, Cz=model.Cz, G=np.array([[0.3], [0.1]]),
        Rww=model.Rww, Rvv=model.Rvv, Rwv=np.array([[np.sqrt(0.05*0.02)]]),
    )
    innovation_filter = StationaryKalmanFilter(innovation_model, method="iterate")
    np.testing.assert_allclose(innovation_filter.P, np.zeros((2, 2)), atol=1e-12)


def check_constrained_closed_loop(model: NormalForm):
    spec = RegulatorSpec(
        N=10, Wz=np.array([[10.0]]), Wu=np.array([[0.1]]), Wdu=np.array([[0.5]]),
        input_constraints=InputConstraints(
            u_min=np.array([-1.0]), u_max=np.array([1.0]),
            du_min=np.array([-0.25]), du_max=np.array([0.25]),
        ),
        soft_output_constraints=SoftOutputConstraint(
            r_min=np.array([-0.6]), r_max=np.array([0.6]),
            lower_l2=np.array([[1e3]]), lower_l1=np.array([[1e2]]),
            upper_l2=np.array([[1e3]]), upper_l1=np.array([[1e2]]),
        ),
    )
    controller = MPCController(model, spec, x0=np.zeros(2))
    plant = LinearPlant(model, x0=np.array([0.4, 0.0]), seed=42)
    y, z = plant.measure()
    np.testing.assert_allclose(z, [0.4], atol=1e-12)
    controller.correct(y)
    applied = controller.regulate(np.array([0.5]))
    solution = controller.last_solution
    U = solution.U
    assert abs(applied[0] - U[0]) < 1e-12
    assert np.all(U >= -1.0 - 1e-8) and np.all(U <= 1.0 + 1e-8)
    moves = np.diff(np.r_[0.0, U])
    assert np.all(np.abs(moves) <= 0.25 + 1e-8)
    lower, upper = solution.blocks["S"], solution.blocks["T"]
    assert min(lower.min(), upper.min()) >= -1e-8
    assert np.all(solution.Z + lower >= -0.6 - 1e-8)
    assert np.all(solution.Z - upper <= 0.6 + 1e-8)

    expected_prior = model.A @ controller.kf.x_hat + model.B @ applied + model.G @ controller.kf.w_hat
    controller.predict(applied)
    np.testing.assert_allclose(controller.kf.x_pred, expected_prior, atol=1e-12)
    next_y, next_z = plant.step(applied)
    assert np.isfinite([next_y[0], next_z[0]]).all()


def main():
    model = synthetic_model()
    check_prediction(model)
    check_filter_and_unconstrained(model)
    check_constrained_closed_loop(model)
    print("Prediction, Kalman timing, unconstrained solve, constraints, and applied-input checks passed.")


if __name__ == "__main__":
    main()
