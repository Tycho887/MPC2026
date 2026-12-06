"""Problem 8 - Unconstrained MPC: one predictive pass for the four design systems.

The regulator is the condensed finite-horizon MPC of Lecture 7 (common/MPC.py)
with the report weights N=20, Wz=10*I, Wu=0.01*I, Wdu=I and NO input or output
constraints, so the QP is solved in the unconstrained (Cholesky) regime.

Scenario (shared with Problems 9 and 10 so the figures are comparable): every
system's Kalman filter is initialized with the true state - the operating
point plus, for the two offset-free systems, the true F3/F4 disturbance bias
W_TRUE in their bias states (the standard systems cannot represent it). One
regulate() call then follows a future setpoint: the operating levels h0 for
the first K_STEP samples, then h0 + R_STEP. The single pass shows the
predicted outputs and control effort of all four systems at once.

Run from code/:  .venv/bin/python problem08/problemformulation.py
Writes results/unconstrained_mpc.{png,pdf,npz}.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.MPC import MPCController, RegulatorSpec, build_qp
from common.four_tank_models import design_systems
from common.plotting import plot_predictions

TS = 5.0
N = 20
K_STEP = 5                        # setpoint step this many samples into the horizon
R_STEP = np.array([4.0, 2.0])     # post-step setpoint deviation [cm]
W_TRUE = np.array([15.0, 0.0])    # true F3/F4 disturbance bias [cm^3/s]

spec = RegulatorSpec(N=N, Wz=10.0 * np.eye(2), Wu=0.01 * np.eye(2), Wdu=np.eye(2))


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


# This is the type of check that we do not need in an acedemic setting.
# If the user defines a wrong type, the code should fail.
# 

def check(systems, spec, states, inputs):
    """Cross-checks for the single pass (run on every execution)."""
    nf = systems[0].model
    x0_dev = np.zeros(nf.nx)
    sp_dev = np.where(np.arange(1, N + 1) >= K_STEP, 1.0, 0.0)[:, None] * R_STEP
    qp = build_qp(nf, spec, x_hat=x0_dev, w_hat=np.zeros(nf.nw),
                  u_prev=np.zeros(nf.nu), R_k=sp_dev.reshape(-1))
    _, blocks = qp.precondition().solve()
    first = systems[0].label
    assert np.allclose(blocks["U"], inputs[first].T.reshape(-1), atol=1e-8), \
        "controller pass disagrees with the dense one-shot QP"

    for std, off in ((0, 1), (2, 3)):
        diff = np.linalg.norm(states[systems[std].label] - states[systems[off].label])
        assert diff > 0.1, f"{systems[off].label} prediction does not react to the bias"
    r_end = R_STEP
    for system in systems:
        z = states[system.label]
        assert np.linalg.norm(z[:, -1] - r_end) < np.linalg.norm(z[:, 0] - r_end), \
            f"{system.label} prediction does not approach the setpoint"
    print("checks passed: dense-QP match, offset-free bias response, setpoint approach")


def main():
    t, setpoint, states, inputs = run_single_pass(spec)
    systems = design_systems(TS)
    check(systems, spec, states, inputs)

    for label, z in states.items():
        print(f"  {label:28s} z(end) = {np.round(z[:, -1], 3)} cm  "
              f"u(0) = {np.round(inputs[label][:, 0], 2)} cm^3/s")

    results = Path(__file__).parent / "results"
    results.mkdir(exist_ok=True)
    plot_predictions(
        t, states, inputs, setpoint,
        z_labels=[f"$\\Delta h_{i+1}$ [cm]" for i in range(2)],
        u_labels=[f"$\\Delta F_{j+1}$ [cm$^3$/s]" for j in range(2)],
        title="Problem 8 - unconstrained MPC: single predictive pass",
        save=results / "unconstrained_mpc",
    )
    np.savez(results / "unconstrained_mpc.npz", t=t, setpoint=setpoint,
             labels=list(states), Z=np.stack(list(states.values())),
             U=np.stack(list(inputs.values())))
    print(f"artifacts written to {results}")


if __name__ == "__main__":
    main()
