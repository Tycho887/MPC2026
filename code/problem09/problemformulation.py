"""Problem 9 - Input-constrained MPC: one predictive pass for the four design systems.

Same regulator, weights, and scenario as Problem 8 (see
problem08/problemformulation.py), but the QP now enforces the input box
constraint U_MIN <= du <= U_MAX on the pump-flow deviations, so it is solved
in the inequality (DAQP) regime. The bounds +/-25 cm^3/s are tightened design
bounds around the operating point u0 = [300;300]: the physical pump limits
([-300, +700] in deviation) can never activate for feasible level references,
which would make this figure identical to Problem 8.

The unconstrained optimum of Problem 8 peaks above 70 cm^3/s, so here the
inputs saturate and the predicted outputs fall short of the setpoint - the
plot shows how the predictions change under input constraints.

Run from code/:  .venv/bin/python problem09/problemformulation.py
Writes results/input_constrained_mpc.{png,pdf,npz}.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.MPC import InputConstraints, MPCController, RegulatorSpec, build_qp
from common.four_tank_models import design_systems
from common.plotting import plot_predictions

TS = 5.0
N = 20
K_STEP = 5                        # setpoint step this many samples into the horizon
R_STEP = np.array([4.0, 2.0])     # post-step setpoint deviation [cm]
W_TRUE = np.array([15.0, 0.0])    # true F3/F4 disturbance bias [cm^3/s]
U_MIN = 0.0 * np.ones(2)        # tightened pump-flow deviation bounds [cm^3/s]
U_MAX = 50.0 * np.ones(2)

spec = RegulatorSpec(
    N=N, Wz=10.0 * np.eye(2), Wu=0.01 * np.eye(2), Wdu=np.eye(2),
    input_constraints=InputConstraints(u_min=U_MIN, u_max=U_MAX),
)


def run_single_pass(spec):
    """One estimate-predict-solve cycle per design system.

    Returns (t, setpoint, states, inputs): t is (N+1,), setpoint (2, N+1),
    states/inputs are dicts label -> (2, N+1) predicted outputs and
    (2, N) predicted inputs, all in deviation variables.
    """
    systems = design_systems(TS)
    z_s = systems[0].model.z_s
    steps = np.arange(1, N + 1)
    sp_dev = np.where(steps >= K_STEP, 1.0, 0.0)[:, None] * R_STEP  # (N, 2)
    R_traj = (z_s + sp_dev).reshape(-1)                             # physical, (N*nz,)
    setpoint = np.vstack([np.zeros(2), sp_dev]).T                   # deviation, (2, N+1)
    t = np.arange(N + 1) * TS

    states, inputs = {}, {}
    for system in systems:
        nf = system.model
        x0_dev = np.zeros(nf.nx)
        if system.nx_base < nf.nx:           # offset-free: true bias in the bias states
            x0_dev[system.nx_base:] = W_TRUE
        mpc = MPCController(nf, spec, x0=nf.x_s + x0_dev, u_prev=nf.u_s)
        mpc.regulate(R_k=R_traj)             # the single predictive pass
        sol = mpc.last_solution
        states[system.label] = np.column_stack([nf.Cz @ x0_dev,
                                                sol.Z.reshape(N, nf.nz).T])
        inputs[system.label] = sol.U.reshape(N, nf.nu).T
    return t, setpoint, states, inputs


def check(systems, spec, states, inputs):
    """Cross-checks for the single pass (run on every execution)."""
    nf = systems[0].model
    sp_dev = np.where(np.arange(1, N + 1) >= K_STEP, 1.0, 0.0)[:, None] * R_STEP
    qp = build_qp(nf, spec, x_hat=np.zeros(nf.nx), w_hat=np.zeros(nf.nw),
                  u_prev=np.zeros(nf.nu), R_k=sp_dev.reshape(-1))
    _, blocks = qp.precondition().solve()
    first = systems[0].label
    assert np.allclose(blocks["U"], inputs[first].T.reshape(-1), atol=1e-6), \
        "controller pass disagrees with the dense one-shot QP"

    for label, u in inputs.items():
        assert np.max(u) <= U_MAX[0] + 1e-6 and np.min(u) >= U_MIN[0] - 1e-6, \
            f"{label} violates the input bounds"
        assert np.max(np.abs(u)) > U_MAX[0] - 1e-6, \
            f"{label} never reaches the input bound (constraint inactive)"
    for std, off in ((0, 1), (2, 3)):
        diff = np.linalg.norm(states[systems[std].label] - states[systems[off].label])
        assert diff > 0.1, f"{systems[off].label} prediction does not react to the bias"
    print("checks passed: dense-QP match, bounds respected and active, bias response")


def main():
    t, setpoint, states, inputs = run_single_pass(spec)
    systems = design_systems(TS)
    check(systems, spec, states, inputs)

    for label, z in states.items():
        print(f"  {label:28s} z(end) = {np.round(z[:, -1], 3)} cm  "
              f"max|u| = {np.max(np.abs(inputs[label])):.2f} cm^3/s")

    results = Path(__file__).parent / "results"
    results.mkdir(exist_ok=True)
    plot_predictions(
        t, states, inputs, setpoint,
        input_bounds=np.column_stack([U_MIN, U_MAX]),
        z_labels=[f"$\\Delta h_{i+1}$ [cm]" for i in range(2)],
        u_labels=[f"$\\Delta F_{j+1}$ [cm$^3$/s]" for j in range(2)],
        title="Problem 9 - input-constrained MPC: single predictive pass",
        save=results / "input_constrained_mpc",
    )
    np.savez(results / "input_constrained_mpc.npz", t=t, setpoint=setpoint,
             labels=list(states), Z=np.stack(list(states.values())),
             U=np.stack(list(inputs.values())))
    print(f"artifacts written to {results}")


if __name__ == "__main__":
    main()
