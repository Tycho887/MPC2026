"""Four-tank design models for MPC Problems 8-11.

Two linear deviation models from the report, exposed as plain numpy matrices:

- ``identified_model``: 6-state realization of the Problem 4 identified
  transfer matrix (eq. (4.6)), one lag state per direct channel and two per
  cross channel.
- ``analytic_model``: 4-state mass-deviation model from the Problem 5
  analytic linearization (Section 5.1) at the u0 = [300;300],
  d0 = [20;20] operating point (same as FourTankSystem.linearize).

Each builder returns a standard model (pump input u = [F1,F2], disturbance
input d = [F3,F4], output y = [h1,h2]) or, with ``augmented=True``, the
offset-free model with integrating F3/F4 bias states from problem06Model.m:
Aa = [A, G; 0, I], Ba = [B; 0], Ca = [C, 0]. Discrete models are exact
zero-order-hold discretizations at Ts (default 5 s), matching
discretizeLinearModel.m ('expm').

``design_systems()`` packages the four combinations {analytic, identified} x
{standard, offset-free} as ``MPC.NormalForm`` objects (with the Problem 6
noise levels and the operating-point steady-state mapping), the common model
source imported by the Problem 8-10 scripts.

All signals are deviations from the operating point; physical flows/levels
are recovered by adding u0, d0 and the steady-state values from
``steady_state()``.
"""
from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

try:
    from common.MPC import NormalForm, RegulatorSpec
except ImportError:  # common/ itself on sys.path
    from MPC import NormalForm, RegulatorSpec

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


# ---------------------------------------------------------------------------
# NormalForm source for the MPC problems (8-11)
# ---------------------------------------------------------------------------

# Noise levels of the Problem 6 filter designs (problem06/exam6.m).
SIGMA_F = 5.0     # stochastic F3/F4 disturbance std [cm^3/s]
SIGMA_Y = 0.5     # level measurement std [cm]
SIGMA_ETA = 1.0   # random-walk increment std of the F3/F4 bias states

DesignSystem = namedtuple("DesignSystem", ["label", "model", "nx_base"])
"""One MPC design system: label, NormalForm, and base-state count.

``nx_base`` counts the states of the underlying standard model; for
offset-free systems the remaining states are the F3/F4 bias states, so a
true disturbance estimate is placed in the initial state with
``x0_dev[nx_base:] = w_true``.
"""


def _to_normal_form(model: StateSpaceModel, x_s_base: np.ndarray,
                    augmented: bool) -> NormalForm:
    nx_base = model.nx - (2 if augmented else 0)
    x_s = np.concatenate([x_s_base, np.zeros(model.nx - nx_base)])
    rww = SIGMA_F**2 * np.eye(2)
    if augmented:
        rww = np.block([[rww, np.zeros((2, 2))],
                        [np.zeros((2, 2)), SIGMA_ETA**2 * np.eye(2)]])
    op = steady_state()
    return NormalForm(
        A=model.A, B=model.B, Cy=model.C, Cz=model.C, G=model.G,
        Rww=rww, Rvv=SIGMA_Y**2 * np.eye(2),
        x_s=x_s, u_s=U0.copy(), y_s=op.h[:2].copy(), z_s=op.h[:2].copy(),
    )


def design_systems(Ts: float = TS_DEFAULT) -> tuple[DesignSystem, ...]:
    """The four MPC design systems: {analytic, identified} x {standard, offset-free}.

    All are deviation models around the [300;300]/[20;20] operating point with
    measured and controlled outputs y = z = [h1, h2]. Steady-state points map
    to physical units: u_s = U0, y_s = z_s = h0, x_s = m0 for the analytic
    mass states and 0 for the identified realization states (which carry no
    physical offset). The offset-free systems append the F3/F4 bias states.
    """
    op = steady_state()
    systems = []
    for label, builder, x_s_base in (
        ("P5 analytic", analytic_model, op.m),
        ("P4 identified", identified_model, np.zeros(6)),
    ):
        for augmented in (False, True):
            model = builder(Ts, augmented=augmented)
            suffix = " + offset-free" if augmented else ""
            systems.append(DesignSystem(
                label=label + suffix,
                model=_to_normal_form(model, x_s_base, augmented),
                nx_base=model.nx - (2 if augmented else 0),
            ))
    return tuple(systems)


# ---------------------------------------------------------------------------
# Nonlinear plant simulator (Problems 11-12)
# ---------------------------------------------------------------------------

class NonlinearFourTankPlant:
    """Nonlinear four-tank SDE plant: port of FourTankSystem.drift with the
    SDE convention of simulateFourTank.m (constant diffusion, so the update
    is Euler-Maruyama with nonnegative-mass projection).

    States are the four tank masses [g]. Per Ts sample the pump input u and
    the disturbance d = d0 + bias + w_k with w_k ~ N(0, sigma_F^2 I) are held
    and the mass balance is integrated with explicit Euler steps of dt.
    Measurements are y = [h1, h2] + v, v ~ N(0, sigma_y^2 I); the controlled
    outputs are the true lower-tank levels z = [h1, h2]. Same measure()/step(u)
    interface as ``MPC.LinearPlant``, so closed-loop drivers are plant-agnostic.
    """

    def __init__(
        self,
        x0: np.ndarray | None = None,
        u_s: np.ndarray = U0,
        d0: np.ndarray = D0,
        bias: np.ndarray | None = None,
        Ts: float = TS_DEFAULT,
        dt: float = 0.5,
        sigma_F: float = SIGMA_F,
        sigma_y: float = SIGMA_Y,
        seed=None,
    ):
        op = steady_state()
        self.u_s = np.asarray(u_s, dtype=float).reshape(2)
        self.d0 = np.asarray(d0, dtype=float).reshape(2)
        self.bias = np.zeros(2) if bias is None else np.asarray(bias, dtype=float).reshape(2)
        self.Ts = float(Ts)
        self.dt = float(dt)
        self.sigma_F = float(sigma_F)
        self.sigma_y = float(sigma_y)
        self.rng = np.random.default_rng(seed)
        self.x = op.m.copy() if x0 is None else np.asarray(x0, dtype=float).reshape(4).copy()
        self.Q, self.U, self.D = routing()

    def _levels(self) -> np.ndarray:
        return np.maximum(self.x, 0.0) / (RHO * TANK_AREA)

    def measure(self) -> tuple[np.ndarray, np.ndarray]:
        """Return noisy measurement y_k and true controlled output z_k."""
        h = self._levels()[:2]
        v = self.rng.normal(0.0, self.sigma_y, 2) if self.sigma_y > 0 else np.zeros(2)
        return h + v, h.copy()

    def step(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Advance the plant one sample with held physical input u_k."""
        u = np.asarray(u, dtype=float).reshape(2)
        w = self.rng.normal(0.0, self.sigma_F, 2) if self.sigma_F > 0 else np.zeros(2)
        d = self.d0 + self.bias + w
        n_sub = max(1, int(round(self.Ts / self.dt)))
        h_step = self.Ts / n_sub
        for _ in range(n_sub):
            q = OUTLET_AREA * np.sqrt(2.0 * GRAVITY * self._levels())
            dx = RHO * (self.Q @ q + self.U @ u + self.D @ d)
            self.x = np.maximum(self.x + h_step * dx, 0.0)
        return self.measure()
