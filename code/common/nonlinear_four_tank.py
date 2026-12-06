"""CasADi four-tank dynamics in absolute mass (g), flow (cm³/s) and level (cm)."""
import casadi as ca
import numpy as np

from common.four_tank_models import GAMMA, GRAVITY, RHO, TANK_AREA, TS_DEFAULT, routing


def rk4(rhs, state, Ts, substeps):
    """Build a symbolic RK4 step with held inputs captured by rhs."""
    if Ts <= 0 or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("Ts must be positive and substeps a positive integer")
    dt = Ts / substeps
    for _ in range(substeps):
        k1 = rhs(state)
        k2 = rhs(state + dt * k1 / 2)
        k3 = rhs(state + dt * k2 / 2)
        k4 = rhs(state + dt * k3)
        state = state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return state


class FourTankModel:
    def __init__(self, Ts=TS_DEFAULT, substeps=4, *, physical=None):
        """With YAML physical constants, accept [a1..a4, gamma1, gamma2]."""
        self.Ts = Ts
        self.substeps = substeps
        self.rho = physical["rho"] if physical else RHO
        gravity = physical["g"] if physical else GRAVITY
        self.mass_per_cm = self.rho * np.broadcast_to(physical["A"] if physical else TANK_AREA, (4,))
        m = ca.SX.sym("mass", 4)
        u = ca.SX.sym("pump", 2)
        d = ca.SX.sym("inflow", 2)
        hydraulic = ca.SX.sym("hydraulic", 6 if physical else 4)
        a = hydraulic[:4]
        gamma = hydraulic[4:] if physical else GAMMA
        h = m / self.mass_per_cm
        # Finite derivative at an empty tank and exactly zero outflow there.
        root_h = ca.fmax(h, 0) / ca.sqrt(ca.fmax(h, 1e-8))
        q = a * ca.sqrt(2 * gravity) * root_h
        self.outflow = ca.Function("outflow", [m, hydraulic], [q])
        drains, _, inflows = routing()
        feeds = ca.vertcat(gamma[0]*u[0], gamma[1]*u[1],
                           (1-gamma[1])*u[1], (1-gamma[0])*u[0]) + inflows @ d
        dm = self.rho * (drains @ q + feeds)
        equilibrium_q = ca.solve(ca.DM(-drains), feeds)
        self.equilibrium = ca.Function("equilibrium", [u, d, hydraulic],
                                       [self.mass_per_cm * (equilibrium_q/a)**2 / (2*gravity)])
        args = [m, u, d, hydraulic]
        self.drift = ca.Function("drift", args, [dm])
        self.jacobian = ca.Function("jacobian_drift", args, [
            ca.jacobian(dm, m), ca.jacobian(dm, u), ca.jacobian(dm, d)])
        self.levels = ca.Function("levels", [m], [h])
        self.measurement = ca.Function("measurement", [m], [h[:2]])
        self.step = ca.Function("mass_step", args, [
            rk4(lambda x: self.drift(x, u, d, hydraulic), m, Ts, substeps)])
