"""Problem 10 - MPC with input and soft output constraints: one predictive pass.

Same regulator, weights, and scenario as Problems 8-9 (see
problem08/problemformulation.py), with the Problem 9 input box constraints
plus SOFT constraints on the predicted outputs: the levels should stay inside
R_MIN <= dz <= R_MAX (deviation), but violations are allowed at a price - the
QP carries slack vectors S, T >= 0 penalized by the L2/L1 weights
W_s2/W_s1 = 10/1 (Lecture 7, Slides 20-23), so it is solved in the
inequality (DAQP) regime with extended variables.

The h1 setpoint (+4 cm) lies OUTSIDE its soft band (cap +3 cm), so the
optimizer trades tracking against slack cost and the predicted h1 settles
just above the cap, paying a visible slack - heavier L1/L2 weights would
make the soft constraint behave like a hard one. h2 (+2 cm) stays inside its
band after startup. Both outputs start below the +1 cm floor. The standard
systems saturate before reaching the +3 cm cap. Input deviations are
constrained to [0, 25] cm^3/s.

Run from code/:  .venv/bin/python problem10/problemformulation.py
Writes results/soft_constrained_mpc.{png,pdf,npz}.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.MPC import (InputConstraints, MPCController, RegulatorSpec,
                        SoftOutputConstraint, build_qp)
from common.four_tank_models import design_systems
from common.plotting import plot_predictions

TS = 5.0
N = 20
K_STEP = 5                        # setpoint step this many samples into the horizon
R_STEP = np.array([4.0, 2.0])     # post-step setpoint deviation [cm]
W_TRUE = np.array([15.0, 0.0])    # true F3/F4 disturbance bias [cm^3/s]
U_MIN = 0.0 * np.ones(2)        # tightened pump-flow deviation bounds [cm^3/s]
U_MAX = 25.0 * np.ones(2)
R_MIN = 1.0 * np.ones(2)         # soft output band [cm]
R_MAX = 3.0 * np.ones(2)
W_SLACK_L2 = 10.0 * np.eye(2)     # slack penalty weights: moderate, so the
W_SLACK_L1 = 1.0 * np.eye(2)      # tracking/slack trade-off is visible

spec = RegulatorSpec(
    N=N, Wz=10.0 * np.eye(2), Wu=0.01 * np.eye(2), Wdu=np.eye(2),
    input_constraints=InputConstraints(u_min=U_MIN, u_max=U_MAX),
    soft_output_constraints=SoftOutputConstraint(
        r_min=R_MIN, r_max=R_MAX,
        lower_l2=W_SLACK_L2, lower_l1=W_SLACK_L1,
        upper_l2=W_SLACK_L2, upper_l1=W_SLACK_L1,
    ),
)


def run_single_pass(spec):
    """One estimate-predict-solve cycle per design system.

    Returns (t, setpoint, states, inputs, blocks): t is (N+1,), setpoint
    (2, N+1), states/inputs are dicts label -> (2, N+1) predicted outputs and
    (2, N) predicted inputs (deviation variables), blocks holds the raw QP
    primal blocks (U, S, T) per system.
    """
    systems = design_systems(TS)
    z_s = systems[0].model.z_s
    steps = np.arange(1, N + 1)
    sp_dev = np.where(steps >= K_STEP, 1.0, 0.0)[:, None] * R_STEP  # (N, 2)
    R_traj = (z_s + sp_dev).reshape(-1)                             # physical, (N*nz,)
    setpoint = np.vstack([np.zeros(2), sp_dev]).T                   # deviation, (2, N+1)
    t = np.arange(N + 1) * TS

    states, inputs, blocks = {}, {}, {}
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
        blocks[system.label] = sol.blocks
    return t, setpoint, states, inputs, blocks


def check(systems, spec, states, inputs, blocks):
    """Cross-checks for the single pass (run on every execution)."""
    nf = systems[0].model
    sp_dev = np.where(np.arange(1, N + 1) >= K_STEP, 1.0, 0.0)[:, None] * R_STEP
    qp = build_qp(nf, spec, x_hat=np.zeros(nf.nx), w_hat=np.zeros(nf.nw),
                  u_prev=np.zeros(nf.nu), R_k=sp_dev.reshape(-1))
    _, dense = qp.precondition().solve()
    first = systems[0].label
    assert np.allclose(dense["U"], inputs[first].T.reshape(-1), atol=1e-6), \
        "controller pass disagrees with the dense one-shot QP"

    for label, u in inputs.items():
        assert np.max(u) <= U_MAX[0] + 1e-6 and np.min(u) >= U_MIN[0] - 1e-6, \
            f"{label} violates the input bounds"
    for system in systems:
        label = system.label
        T = blocks[label]["T"].reshape(N, nf.nz)
        S = blocks[label]["S"].reshape(N, nf.nz)
        predicted = states[label][:, 1:].T
        assert np.allclose(S, np.maximum(R_MIN - predicted, 0), atol=1e-6), \
            f"{label} lower slack disagrees with the predicted level shortfall"
        assert np.allclose(T, np.maximum(predicted - R_MAX, 0), atol=1e-6), \
            f"{label} upper slack disagrees with the predicted level excess"
        if system.nx_base < system.model.nx:
            assert T[:, 0].max() > 0.05, \
                f"{label} should pay visible slack: its h1 prediction exceeds the soft cap"
        else:
            assert T[:, 0].max() < 0.05, \
                f"{label} is input-limited below the soft cap and should need no slack"
    print("checks passed: dense-QP match, input bounds, soft-band slack pattern")


def main():
    t, setpoint, states, inputs, blocks = run_single_pass(spec)
    systems = design_systems(TS)
    check(systems, spec, states, inputs, blocks)

    for label, z in states.items():
        print(f"  {label:28s} z(end) = {np.round(z[:, -1], 3)} cm  "
              f"max|u| = {np.max(np.abs(inputs[label])):.2f} cm^3/s")

    results = Path(__file__).parent / "results"
    results.mkdir(exist_ok=True)
    plot_predictions(
        t, states, inputs, setpoint,
        input_bounds=np.column_stack([U_MIN, U_MAX]),
        output_band=np.column_stack([R_MIN, R_MAX]),
        z_labels=[f"$\\Delta h_{i+1}$ [cm]" for i in range(2)],
        u_labels=[f"$\\Delta F_{j+1}$ [cm$^3$/s]" for j in range(2)],
        title="Problem 10 - input + soft output constraints: single predictive pass",
        save=results / "soft_constrained_mpc",
    )
    np.savez(results / "soft_constrained_mpc.npz", t=t, setpoint=setpoint,
             labels=list(states), Z=np.stack(list(states.values())),
             U=np.stack(list(inputs.values())))
    print(f"artifacts written to {results}")


if __name__ == "__main__":
    main()
