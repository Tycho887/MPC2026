"""Four-tank design models for MPC Problems 8-11.

Two linear deviation models from the report, exposed as plain numpy matrices:

- ``identified_model``: 6-state realization of the Problem 4 identified
  transfer matrix (eq. (4.6)), one lag state per direct channel and two per
  cross channel.
- ``analytic_model``: 4-state mass-deviation model from the Problem 5
  analytic linearization (Section 5.1) at the u0 = [300;300],
  d0 = [20;20] operating point (same as linearizeFourTank.m).

Each builder returns a standard model (pump input u = [F1,F2], disturbance
input d = [F3,F4], output y = [h1,h2]) or, with ``augmented=True``, the
offset-free model with integrating F3/F4 bias states from problem06Model.m:
Aa = [A, G; 0, I], Ba = [B; 0], Ca = [C, 0]. Discrete models are exact
zero-order-hold discretizations at Ts (default 5 s), matching
discretizeLinearModel.m ('expm').

All signals are deviations from the operating point; physical flows/levels
are recovered by adding u0, d0 and the steady-state values from
``steady_state()``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

# Physical parameters (fourTankParameters.m); units cm, g, s.
OUTLET_AREA = 1.2272            # a_i [cm^2]
TANK_AREA = 380.1327            # A_i [cm^2]
GAMMA = np.array([0.6, 0.7])    # pump fractions to the lower tanks
GRAVITY = 981.0                 # g [cm/s^2]
RHO = 1.0                       # water density [g/cm^3]

# Operating point of the identification experiments and Problems 5-11.
U0 = np.array([300.0, 300.0])   # pump flows [cm^3/s]
D0 = np.array([20.0, 20.0])     # disturbance inflows F3, F4 [cm^3/s]

TS_DEFAULT = 5.0                # sampling time [s]

# Problem 4 identified channels G_ij(s) = K / prod_i(1 + T_i s), eq. (4.6),
# keyed by (output, input) with outputs h1, h2 and inputs F1, F2.
IDENTIFIED_CHANNELS = {
    (0, 0): (0.126480, (83.9148,)),
    (0, 1): (0.0600034, (37.3589, 76.0941)),
    (1, 0): (0.0990653, (32.6327, 109.7353)),
    (1, 1): (0.179349, (101.1440,)),
}


@dataclass
class OperatingPoint:
    u: np.ndarray   # pump flows [cm^3/s]
    d: np.ndarray   # disturbance inflows [cm^3/s]
    q: np.ndarray   # tank outlet flows [cm^3/s]
    h: np.ndarray   # tank levels [cm]
    m: np.ndarray   # tank masses [g]
    T: np.ndarray   # tank time constants 2*A*h/q [s]


@dataclass
class StateSpaceModel:
    """Deviation model x+ = A x + B u + G d, y = C x + D u.

    For an augmented (offset-free) model the state is [x; w] with the F3/F4
    bias w entering prediction through A, and G = [G_d, 0; 0, I] is the
    process-noise input for filter design (white disturbance plus
    random-walk bias increments), as in problem06Model.m.
    """
    A: np.ndarray
    B: np.ndarray
    G: np.ndarray
    C: np.ndarray
    D: np.ndarray
    Ts: float | None = None
    state_names: tuple[str, ...] = ()

    @property
    def nx(self) -> int:
        return self.A.shape[0]

    @property
    def nu(self) -> int:
        return self.B.shape[1]

    @property
    def nd(self) -> int:
        return self.G.shape[1]

    @property
    def ny(self) -> int:
        return self.C.shape[0]


def routing() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drainage, pump and disturbance routing matrices (fourTankRouting.m)."""
    Q = np.array([[-1.0, 0.0, 1.0, 0.0],
                  [0.0, -1.0, 0.0, 1.0],
                  [0.0, 0.0, -1.0, 0.0],
                  [0.0, 0.0, 0.0, -1.0]])
    U = np.array([[GAMMA[0], 0.0],
                  [0.0, GAMMA[1]],
                  [0.0, 1.0 - GAMMA[1]],
                  [1.0 - GAMMA[0], 0.0]])
    D = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    return Q, U, D


def steady_state(u: np.ndarray = U0, d: np.ndarray = D0) -> OperatingPoint:
    """Equilibrium for constant pump and disturbance flows (fourTankSteadyState.m)."""
    Q, U, D = routing()
    q = np.linalg.solve(Q, -(U @ u + D @ d))
    h = (q / OUTLET_AREA) ** 2 / (2.0 * GRAVITY)
    m = RHO * TANK_AREA * h
    return OperatingPoint(u, d, q, h, m, 2.0 * TANK_AREA * h / q)


def analytic_continuous() -> StateSpaceModel:
    """Chapter 5 Jacobian linearization at the operating point (4 mass states)."""
    op = steady_state()
    Q, U, D = routing()
    A = RHO * Q @ np.diag(op.q / (2.0 * op.m))
    B = RHO * U
    E = RHO * D
    C = np.hstack([np.eye(2) / (RHO * TANK_AREA), np.zeros((2, 2))])
    return StateSpaceModel(A, B, E, C, np.zeros((2, 2)),
                           state_names=("m1", "m2", "m3", "m4"))


def identified_continuous() -> StateSpaceModel:
    """Realization of the Problem 4 identified transfer matrix (6 states).

    Each direct channel contributes one lag state, each cross channel two
    (upper-tank lag followed by lower-tank lag), so every channel keeps its
    identified DC gain and poles exactly.

    The identified model has no measured disturbance channel. F3 and F4
    enter the upper tanks through the same paths as the cross-coupling
    fractions, so the disturbance input reuses the cross-channel dynamics
    with the input gain scaled by 1/(1 - gamma): F3 drives the (h1 <- F2)
    states and F4 the (h2 <- F1) states.
    """
    A = np.zeros((6, 6))
    B = np.zeros((6, 2))
    E = np.zeros((6, 2))
    C = np.zeros((2, 6))
    names = []
    first_state = {}
    state = 0
    for (out, inp), (gain, taus) in IDENTIFIED_CHANNELS.items():
        first_state[(out, inp)] = state
        for k, tau in enumerate(taus):
            A[state, state] = -1.0 / tau
            if k > 0:
                A[state, state - 1] = 1.0 / tau
            names.append(f"g{out + 1}{inp + 1}" if len(taus) == 1 else f"g{out + 1}{inp + 1}_{k + 1}")
            state += 1
        B[first_state[(out, inp)], inp] = 1.0 / taus[0]
        C[out, state - 1] = gain
    E[first_state[(0, 1)], 0] = 1.0 / ((1.0 - GAMMA[1]) * IDENTIFIED_CHANNELS[(0, 1)][1][0])
    E[first_state[(1, 0)], 1] = 1.0 / ((1.0 - GAMMA[0]) * IDENTIFIED_CHANNELS[(1, 0)][1][0])
    return StateSpaceModel(A, B, E, C, np.zeros((2, 2)), state_names=tuple(names))


def discretize(model: StateSpaceModel, Ts: float = TS_DEFAULT) -> StateSpaceModel:
    """Exact ZOH discretization with held pump and disturbance inputs (expm)."""
    nx, nu = model.nx, model.nu
    aug = np.zeros((nx + model.nu + model.nd, nx + model.nu + model.nd))
    aug[:nx, :nx] = model.A
    aug[:nx, nx:nx + nu] = model.B
    aug[:nx, nx + nu:] = model.G
    phi = expm(aug * Ts)
    return StateSpaceModel(phi[:nx, :nx], phi[:nx, nx:nx + nu], phi[:nx, nx + nu:],
                           model.C.copy(), model.D.copy(), Ts=Ts,
                           state_names=model.state_names)


def offset_free(model: StateSpaceModel) -> StateSpaceModel:
    """Augment a discrete model with integrating F3/F4 bias states (offset free)."""
    if model.Ts is None:
        raise ValueError("offset_free expects a discrete model; call discretize first")
    nx, nw = model.nx, model.nd
    A = np.block([[model.A, model.G],
                  [np.zeros((nw, nx)), np.eye(nw)]])
    B = np.vstack([model.B, np.zeros((nw, model.nu))])
    G = np.block([[model.G, np.zeros((nx, nw))],
                  [np.zeros((nw, model.nd)), np.eye(nw)]])
    C = np.hstack([model.C, np.zeros((model.ny, nw))])
    return StateSpaceModel(A, B, G, C, model.D.copy(), Ts=model.Ts,
                           state_names=model.state_names + ("F3", "F4"))


def analytic_model(Ts: float = TS_DEFAULT, augmented: bool = False) -> StateSpaceModel:
    """Problem 5 analytic model, ZOH-discretized; optionally offset-free."""
    model = discretize(analytic_continuous(), Ts)
    return offset_free(model) if augmented else model


def identified_model(Ts: float = TS_DEFAULT, augmented: bool = False) -> StateSpaceModel:
    """Problem 4 identified model, ZOH-discretized; optionally offset-free."""
    model = discretize(identified_continuous(), Ts)
    return offset_free(model) if augmented else model
