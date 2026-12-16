"""Paired, measurement-only feedback on the nonlinear MATLAB SDE.

The two controllers share an initial measurement but receive their own later
plant trajectories. Archives store absolute masses, flows, and levels; each
horizon starts at the corrected estimate and its first level is a successor.
"""
import numpy as np

from common.CDEKF import CDEKF
from common.MPC import MPCController
from common.NMPC import NMPC
from common.matlab2python import MatlabPlant
from problem12.identification import prior


def closed_loop(engine, exp, model, params):
    cfg = exp.settings["problem_12"]["exp_6"]
    u0, d0 = exp.op["u"].astype(float), exp.op["d"].astype(float)
    spec = exp.regulator(cfg["controller"])
    design = next(d for d in exp.designs if d.label == cfg["linear_comparison"])
    linear = MPCController(design.model, spec)
    nonlinear = NMPC(model, spec, u_nominal=u0, z_nominal=exp.op["z"])
    noise = exp.settings["problem_6"]
    ekf = CDEKF(model, bias_diffusion=noise["bias_walk_sd"]/np.sqrt(exp.Ts))
    x = prior(model, u0, d0, params)
    P = np.diag([noise["mass_prior_sd"]**2]*4 + [noise["bias_prior_sd"]**2]*2)
    seed = int(np.random.SeedSequence(exp.settings["problem_11"]["base_seed"])
               .spawn(1)[0].generate_state(1)[0])
    plant = MatlabPlant(engine, "sde", seed=seed, bias=exp.bias)
    T, N = len(exp.t)-1, spec.N
    u_prev = u0.copy()
    bounds = u0[:, None] + np.column_stack((spec.input_constraints.u_min, spec.input_constraints.u_max))
    band = exp.op["z"][:, None] + np.column_stack((spec.soft_output_constraints.r_min,
                                                   spec.soft_output_constraints.r_max))
    data = dict(t=exp.t.astype(float), reference=exp.reference, seed=seed, mean_flow=d0[:, None]+exp.bias,
                mass_per_cm=model.mass_per_cm, pump_bounds=bounds, height_band=band,
                fitted_parameters=params, linear_design=design.label,
                nmpc_covariance=np.empty((T+1, 6, 6)), nmpc_mass_plan=np.empty((T, 4, N+1)),
                nmpc_residual=np.empty(T), nmpc_status=np.empty(T, dtype="U48"))
    for name in ("nmpc", "linear"):
        for field, shape in (("mass", (4,T+1)), ("y", (2,T+1)), ("estimate", (6,T+1)),
                             ("innovation", (2,T+1)), ("u", (2,T)), ("level_plan", (T,2,N)),
                             ("pump_plan", (T,2,N)), ("lower_slack", (T,2,N)), ("upper_slack", (T,2,N))):
            data[name+"_"+field] = np.empty(shape)

    y, _ = plant.measure()
    for k in range(T+1):
        # The initial condition has one common column; each trajectory then has its own.
        measurements = np.broadcast_to(np.asarray(y).reshape(2, -1), (2, 2))
        masses = np.broadcast_to(np.asarray(plant.x).reshape(4, -1), (4, 2))
        for i, name in enumerate(("nmpc", "linear")):
            data[name+"_y"][:, k] = measurements[:, i]
            data[name+"_mass"][:, k] = masses[:, i]
        x, P, innovation, _ = ekf.correct(x, P, measurements[:, 0], params[7])
        data["nmpc_estimate"][:, k], data["nmpc_covariance"][k] = x, P
        data["nmpc_innovation"][:, k] = innovation
        x_linear, _ = linear.correct(measurements[:, 1])
        # Store both estimates as four absolute masses and two absolute mean flows.
        data["linear_estimate"][:, k] = np.r_[x_linear[:4], d0+x_linear[4:]]
        data["linear_innovation"][:, k] = linear.kf.innovation
        if k == T:
            break

        ref = exp.reference[:, k]
        try:
            sol = nonlinear.solve(x[:4], x[4:], u_prev, ref, params[:6])
            linear_input = linear.regulate(ref)
        except RuntimeError as err:
            raise RuntimeError(f"Feedback solve failed at t={exp.t[k]} s: {err}") from err
        data["nmpc_u"][:, k] = u_prev = sol.first_move
        data["nmpc_mass_plan"][k], data["nmpc_level_plan"][k] = sol.mass, sol.levels[:, 1:]
        data["nmpc_pump_plan"][k] = sol.u
        data["nmpc_lower_slack"][k], data["nmpc_upper_slack"][k] = sol.lower_slack, sol.upper_slack
        data["nmpc_status"][k], data["nmpc_residual"][k] = sol.status, sol.max_continuity_residual
        qp = linear.last_solution
        data["linear_u"][:, k] = linear_input
        data["linear_pump_plan"][k] = qp.U.reshape(N, 2).T + u0[:, None]
        data["linear_level_plan"][k] = qp.Z.reshape(N, 2).T + exp.op["z"][:, None]
        data["linear_lower_slack"][k] = qp.blocks["S"].reshape(N, 2).T
        data["linear_upper_slack"][k] = qp.blocks["T"].reshape(N, 2).T

        x, P = ekf.predict(x, P, u_prev, params[:6], params[6])
        linear.predict(linear_input)
        y, _ = plant.step(np.column_stack((u_prev, linear_input)))
    return data
