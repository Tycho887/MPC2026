"""Numerical checks for the shared four-tank CD-EKF and shooting regulator."""
import argparse
from dataclasses import replace
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.CDEKF import CDEKF
from common.MPC import InputConstraints, RegulatorSpec
from common.NMPC import NMPC
from common.four_tank_models import (D0, OUTLET_AREA, PUMP_LIMITS, RHO, TANK_AREA,
                                     U0, analytic_continuous, steady_state)
from common.nonlinear_four_tank import FourTankModel

AREAS = np.full(4, OUTLET_AREA)
SIGMA_D = 0.4
SIGMA_Y = 0.2
P0 = np.diag(np.r_[RHO*TANK_AREA*np.array([5, 5, 2, 2]), [5, 5]]**2)


def check_model_and_filter(model):
    op = steady_state()
    args = op.m, U0, D0, AREAS
    np.testing.assert_allclose(model.drift(*args), np.zeros((4, 1)), atol=1e-12)
    linear = analytic_continuous()
    for actual, expected in zip(model.jacobian(*args), (linear.A, linear.B, linear.G)):
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    # At equilibrium the Jacobian is constant. Integrate the covariance
    # independently via a matrix exponential to check the continuous noise units.
    ekf = CDEKF(model)
    F = np.zeros((6, 6))
    F[:4] = np.column_stack((linear.A, linear.G))
    Q = np.diag([0.0] * 4 + [SIGMA_D**2] * 2)
    block = expm(model.Ts * np.block([[F, Q], [np.zeros_like(F), -F.T]]))
    A = block[:6, :6]
    expected = A @ P0 @ A.T + block[:6, 6:] @ A.T
    x0 = np.r_[op.m, D0]
    xp, Pp = ekf.predict(x0, P0, U0, AREAS, SIGMA_D)
    np.testing.assert_allclose(xp, x0)
    np.testing.assert_allclose(Pp, expected, rtol=5e-5, atol=1e-4)

    # Generate a short record directly from the shared nonlinear transition.
    # Seeded sensor noise exercises correction without another experiment driver.
    rng = np.random.default_rng(12)
    k = np.arange(20)
    u = U0[:, None] + np.vstack((50*np.sin(k/4), 40*np.cos(k/5)))
    y = np.empty((2, 21))
    mass = op.m.copy()
    y[:, 0] = np.asarray(model.measurement(mass)).ravel() + rng.normal(0, SIGMA_Y, 2)
    for j in range(20):
        mass = np.asarray(model.step(mass, u[:, j], D0, AREAS)).ravel()
        y[:, j+1] = np.asarray(model.measurement(mass)).ravel() + rng.normal(0, SIGMA_Y, 2)
    fit = ekf.run(u, y, x0, P0, AREAS, SIGMA_D, SIGMA_Y)
    np.testing.assert_allclose(fit.predicted_y[:, 0], op.h[:2])
    next_m = model.step(fit.posterior[:4, 0], u[:, 0], fit.posterior[4:, 0], AREAS)
    np.testing.assert_allclose(fit.predicted_y[:, 1], np.asarray(model.measurement(next_m)).ravel())
    np.testing.assert_allclose(fit.innovation, y - fit.predicted_y)
    np.testing.assert_allclose(fit.covariance, fit.covariance.swapaxes(1, 2), atol=1e-12)
    assert np.linalg.eigvalsh(fit.covariance).min() >= -1e-10


def check_shooting(model):
    op = steady_state()
    bounds = InputConstraints(PUMP_LIMITS[:, 0] - U0, PUMP_LIMITS[:, 1] - U0)
    spec = RegulatorSpec(N=20, Wz=10*np.eye(2), Wu=0.01*np.eye(2),
                         Wdu=np.eye(2), input_constraints=bounds)
    controller = NMPC(model, spec)
    at_rest = controller.solve(op.m, D0, U0, op.h[:2], AREAS)
    np.testing.assert_allclose(at_rest.u, np.tile(U0[:, None], (1, controller.N)), atol=1e-6)
    reference = np.tile(op.h[:2, None], (1, controller.N))
    reference[:, 3:] += np.array([[4.0], [2.0]])
    step = controller.solve(op.m, D0, U0, reference, AREAS)
    assert np.all(step.u >= PUMP_LIMITS[:, :1]) and np.all(step.u <= PUMP_LIMITS[:, 1:])
    assert step.max_continuity_residual < 1e-7
    np.testing.assert_array_equal(step.first_move, step.u[:, 0])
    np.testing.assert_allclose(step.mass[:, 0], op.m, atol=1e-8)
    assert np.linalg.norm(step.levels[:, -1] - reference[:, -1]) < np.linalg.norm([4.0, 2.0])
    m = op.m
    for k, u in enumerate(step.u.T):
        ode = solve_ivp(lambda t, x: np.asarray(model.drift(x, u, D0, AREAS)).ravel(),
                        (0, model.Ts), m, rtol=1e-10, atol=1e-10)
        assert ode.success
        m = ode.y[:, -1]
        np.testing.assert_allclose(step.mass[:, k + 1], m, atol=1e-4, rtol=0)

    # Tight asymmetric bounds must visibly constrain both absolute pump flows.
    tight = InputConstraints(np.zeros(2), np.array([1.0, 2.0]))
    limited = NMPC(model, replace(spec, input_constraints=tight))
    sol = limited.solve(op.m, D0, U0, reference, AREAS)
    assert np.all(sol.u >= U0[:, None] - 1e-8)
    np.testing.assert_allclose(sol.u.max(axis=1), U0 + tight.u_max, atol=1e-6)


def check_records(folder, replay):
    from common.mpc_experiment import Experiment
    from problem12.identification import likelihood, prior

    exp = Experiment()
    model = FourTankModel(exp.Ts, physical=exp.settings["fourtank_constants"])
    with np.load(folder/"identification.npz") as archive:
        fit = dict(archive)
    with np.load(folder/"closed_loop.npz") as archive:
        loop = dict(archive)
    p = fit["fitted_parameters"]
    np.testing.assert_array_equal(loop["fitted_parameters"], p)
    assert np.all(p > 0) and np.all(p[4:6] < 1)
    assert fit["train_seed"] != fit["validation_seed"]
    ekf = CDEKF(model, bias_diffusion=0.0)
    u0, d0 = exp.op["u"].astype(float), exp.op["d"].astype(float)
    for label in ("true", "fitted"):
        params = fit[label+"_parameters"]
        run = ekf.run(fit["validation_u"], fit["validation_y"], prior(model, u0, d0, params),
                      np.zeros((6, 6)), params[:6], *params[6:])
        np.testing.assert_allclose(run.predicted_y, fit[label+"_prior_y"])
        np.testing.assert_allclose(run.innovation, fit["validation_y"]-run.predicted_y)
        np.testing.assert_allclose(run.nll.mean(), fit[label+"_mean_nll"])
        np.testing.assert_allclose(run.posterior, fit[label+"_posterior"])
    # Test the objective used by the optimizer against sequential filtering.
    u, y = fit["train_u"][:, :12], fit["train_y"][:, :13]
    cost = likelihood(model, ekf, u, y, u0, d0)
    run = ekf.run(u, y, prior(model, u0, d0, p), np.zeros((6, 6)), p[:6], *p[6:])
    loss, gradient = cost(np.log(p))
    np.testing.assert_allclose(float(loss), run.nll.sum())
    eps = 1e-5
    numeric = [(float(cost(np.log(p)+step)[0])-float(cost(np.log(p)-step)[0]))/(2*eps)
               for step in eps*np.eye(8)]
    np.testing.assert_allclose(np.asarray(gradient).ravel(), numeric, atol=1e-5, rtol=1e-5)

    T = len(exp.t)-1
    np.testing.assert_array_equal(loop["t"], exp.t)
    np.testing.assert_array_equal(loop["reference"], exp.reference)
    assert set(loop["nmpc_status"]) <= {"Solve_Succeeded", "Solved_To_Acceptable_Level"}
    assert loop["nmpc_residual"].max() < 1e-7
    np.testing.assert_allclose(loop["nmpc_mass_plan"][:,:,0].T, loop["nmpc_estimate"][:4,:T], atol=1e-8)
    for name in ("linear", "nmpc"):
        pumps = loop[name+"_pump_plan"]
        np.testing.assert_allclose(pumps[:,:,0].T, loop[name+"_u"], atol=1e-8)
        low, high = loop["pump_bounds"].T
        assert (pumps >= low[:, None]-1e-7).all() and (pumps <= high[:, None]+1e-7).all()
        z = loop[name+"_level_plan"]
        low, high = loop["height_band"].T
        s, t = loop[name+"_lower_slack"], loop[name+"_upper_slack"]
        assert min(s.min(), t.min()) >= -1e-7
        assert (z+s >= low[:, None]-1e-7).all() and (z-t <= high[:, None]+1e-7).all()

    # Check the timing and endpoint of the entire feedback filter independently.
    noise = exp.settings["problem_6"]
    bias_sd = noise["bias_walk_sd"]/np.sqrt(exp.Ts)
    ekf = CDEKF(model, bias_diffusion=bias_sd)
    P0 = np.diag([noise["mass_prior_sd"]**2]*4 + [noise["bias_prior_sd"]**2]*2)
    x0 = prior(model, u0, d0, p)
    run = ekf.run(loop["nmpc_u"], loop["nmpc_y"], x0, P0, p[:6], *p[6:])
    np.testing.assert_allclose(run.posterior, loop["nmpc_estimate"])
    np.testing.assert_allclose(run.covariance, loop["nmpc_covariance"])
    assert np.linalg.eigvalsh(run.covariance).min() >= -1e-9
    # Constant Jacobian at equilibrium gives an independent Van Loan covariance step.
    A, _, G = model.jacobian(x0[:4], u0, d0, p[:6])
    F = np.zeros((6, 6))
    F[:4] = np.column_stack((np.asarray(A), np.asarray(G)))
    Q = np.diag([0, 0] + [(model.rho*p[6])**2]*2 + [bias_sd**2]*2)
    block = expm(exp.Ts*np.block([[F, Q], [np.zeros_like(F), -F.T]]))
    phi = block[:6, :6]
    _, predicted = ekf.predict(x0, P0, u0, p[:6], p[6])
    np.testing.assert_allclose(predicted, (phi@P0 + block[:6, 6:])@phi.T, rtol=5e-5, atol=1e-4)

    if replay:
        import matlab
        import matlab.engine
        from common.matlab2python import MatlabPlant

        with matlab.engine.start_matlab() as engine:
            plant = MatlabPlant(engine, "sde", seed=int(loop["seed"]), bias=exp.bias)
            constants = dict(plant.config["p"])
            constants["a"] = matlab.double(p[:4,None])
            constants["gamma"] = matlab.double(p[4:6,None])
            mat_op = engine.feval("FourTankSystem.steadyState", matlab.double(u0[:,None]),
                                  matlab.double(d0[:,None]), constants)
            np.testing.assert_allclose(mat_op["x"], x0[:4,None])
            m, u = x0[:4]*[0.8, 1.1, 1.2, 0.9], u0+[50., -30.]
            dx = engine.feval("FourTankSystem.drift", 0., matlab.double(m[:,None]),
                              matlab.double(u[:,None]), matlab.double(d0[:,None]), constants)
            np.testing.assert_allclose(dx, model.drift(m, u, d0, p[:6]), atol=1e-11)
            for k in range(T):
                y, _ = plant.step(np.column_stack((loop["nmpc_u"][:,k], loop["linear_u"][:,k])))
                for i, name in enumerate(("nmpc", "linear")):
                    np.testing.assert_allclose(y[:,i], loop[name+"_y"][:,k+1], atol=1e-12)
                    np.testing.assert_allclose(np.asarray(plant.x)[:,i], loop[name+"_mass"][:,k+1], atol=1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="also verify saved MATLAB experiment records")
    parser.add_argument("--matlab", action="store_true", help="replay the paired MATLAB plant with --results")
    args = parser.parse_args()
    if args.matlab and args.results is None:
        parser.error("--matlab needs --results")
    if args.results is not None:
        check_records(args.results, args.matlab)
        print("Saved PEM likelihood, forecasts, covariances, pump bounds, slack and first moves agree.")
        if args.matlab:
            print("MATLAB equilibrium, drift and both seeded plant trajectories agree.")
    model = FourTankModel()
    check_model_and_filter(model)
    check_shooting(model)
    print("Passed equilibrium, Jacobian, CD-EKF covariance and timing, replay, and NMPC rollout checks.")
