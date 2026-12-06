"""Numerical checks for the shared four-tank CD-EKF and shooting regulator."""
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.CDEKF import CDEKF
from common.MPC import InputConstraints
from common.NMPC import NMPC
from common.four_tank_models import (D0, PUMP_LIMITS, U0, analytic_continuous,
                                     steady_state, tracking_spec)
from common.nonlinear_four_tank import FourTankModel
from problem12.experiment import P0, TRUE_PARAMETERS, estimate, simulate


def check_model_and_filter(model):
    op = steady_state()
    areas = TRUE_PARAMETERS[:4]
    args = op.m, U0, D0, areas
    np.testing.assert_allclose(model.drift(*args), np.zeros((4, 1)), atol=1e-12)
    linear = analytic_continuous()
    for actual, expected in zip(model.jacobian(*args), (linear.A, linear.B, linear.G)):
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    # At equilibrium the Jacobian is constant. Integrate the covariance
    # independently via a matrix exponential to check the continuous noise units.
    ekf = CDEKF(model)
    F = np.zeros((6, 6))
    F[:4] = np.column_stack((linear.A, linear.G))
    Q = np.diag([0.0] * 4 + [TRUE_PARAMETERS[4]**2] * 2)
    block = expm(model.Ts * np.block([[F, Q], [np.zeros_like(F), -F.T]]))
    A = block[:6, :6]
    expected = A @ P0 @ A.T + block[:6, 6:] @ A.T
    x0 = np.r_[op.m, D0]
    xp, Pp = ekf.predict(x0, P0, U0, areas, TRUE_PARAMETERS[4])
    np.testing.assert_allclose(xp, x0)
    np.testing.assert_allclose(Pp, expected, rtol=5e-5, atol=1e-4)

    data = simulate(model, 20, 12)
    replay = simulate(model, 20, 12)
    for field in ("u", "x", "y"):
        np.testing.assert_array_equal(getattr(data, field), getattr(replay, field))
    fit = estimate(ekf, data, TRUE_PARAMETERS)
    np.testing.assert_allclose(fit.predicted_y[:, 0], op.h[:2])
    next_m = model.step(fit.posterior[:4, 0], data.u[:, 0], fit.posterior[4:, 0], areas)
    np.testing.assert_allclose(fit.predicted_y[:, 1], np.asarray(model.measurement(next_m)).ravel())
    np.testing.assert_allclose(fit.innovation, data.y - fit.predicted_y)
    np.testing.assert_allclose(fit.covariance, fit.covariance.swapaxes(1, 2), atol=1e-12)
    assert np.linalg.eigvalsh(fit.covariance).min() >= -1e-10


def check_shooting(model):
    op = steady_state()
    areas = TRUE_PARAMETERS[:4]
    bounds = InputConstraints(PUMP_LIMITS[:, 0] - U0, PUMP_LIMITS[:, 1] - U0)
    controller = NMPC(model, tracking_spec(input_constraints=bounds))
    at_rest = controller.solve(op.m, D0, U0, op.h[:2], areas)
    np.testing.assert_allclose(at_rest.u, np.tile(U0[:, None], (1, controller.N)), atol=1e-6)
    reference = np.tile(op.h[:2, None], (1, controller.N))
    reference[:, 3:] += np.array([[4.0], [2.0]])
    step = controller.solve(op.m, D0, U0, reference, areas)
    assert np.all(step.u >= PUMP_LIMITS[:, :1]) and np.all(step.u <= PUMP_LIMITS[:, 1:])
    assert step.max_continuity_residual < 1e-7
    np.testing.assert_array_equal(step.first_move, step.u[:, 0])
    np.testing.assert_allclose(step.mass[:, 0], op.m, atol=1e-8)
    assert np.linalg.norm(step.levels[:, -1] - reference[:, -1]) < np.linalg.norm([4.0, 2.0])
    m = op.m
    for k, u in enumerate(step.u.T):
        ode = solve_ivp(lambda t, x: np.asarray(model.drift(x, u, D0, areas)).ravel(),
                        (0, model.Ts), m, rtol=1e-10, atol=1e-10)
        assert ode.success
        m = ode.y[:, -1]
        np.testing.assert_allclose(step.mass[:, k + 1], m, atol=1e-4, rtol=0)

    # Tight asymmetric bounds must visibly constrain both absolute pump flows.
    tight = InputConstraints(np.zeros(2), np.array([1.0, 2.0]))
    limited = NMPC(model, tracking_spec(input_constraints=tight))
    sol = limited.solve(op.m, D0, U0, reference, areas)
    assert np.all(sol.u >= U0[:, None] - 1e-8)
    np.testing.assert_allclose(sol.u.max(axis=1), U0 + tight.u_max, atol=1e-6)


if __name__ == "__main__":
    model = FourTankModel()
    check_model_and_filter(model)
    check_shooting(model)
    print("Passed equilibrium, Jacobian, CD-EKF covariance and timing, replay, and NMPC rollout checks.")
