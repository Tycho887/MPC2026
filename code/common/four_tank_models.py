"""Continuous four-tank quantities used by the Problem 12 nonlinear controller."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from common.MPC import RegulatorSpec
except ImportError:  # common/ itself on sys.path
    from MPC import RegulatorSpec

# Physical parameters (experiments.yaml); units cm, g, s.
OUTLET_AREA = 1.2272            # a_i [cm^2]
TANK_AREA = 380.1327            # A_i [cm^2]
GAMMA = np.array([0.6, 0.7])    # pump fractions to the lower tanks
GRAVITY = 981.0                 # g [cm/s^2]
RHO = 1.0                       # water density [g/cm^3]

# Operating point of the identification experiments and Problems 5-11.
U0 = np.array([300.0, 300.0])   # pump flows [cm^3/s]
D0 = np.array([20.0, 20.0])     # disturbance inflows F3, F4 [cm^3/s]

TS_DEFAULT = 5.0                # sampling time [s]
PUMP_LIMITS = np.array([[0.0, 1000.0], [0.0, 1000.0]])  # physical cm³/s


def tracking_spec(*, input_constraints=None, soft_output_constraints=None):
    """Four-tank horizon and square-root cost weights used in Problems 11–12."""
    return RegulatorSpec(N=20, Wz=10.0 * np.eye(2), Wu=0.01 * np.eye(2),
                         Wdu=np.eye(2), input_constraints=input_constraints,
                         soft_output_constraints=soft_output_constraints)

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
    """Continuous state, pump, disturbance, and output matrices."""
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
    """Drainage, pump and disturbance routing matrices (FourTankSystem.routing)."""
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


def steady_state(u: np.ndarray = U0, d: np.ndarray = D0,
                 outlet_areas=OUTLET_AREA) -> OperatingPoint:
    """Equilibrium for constant pump and disturbance flows (FourTankSystem.steadyState)."""
    Q, U, D = routing()
    q = np.linalg.solve(Q, -(U @ u + D @ d))
    h = (q / outlet_areas) ** 2 / (2.0 * GRAVITY)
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
