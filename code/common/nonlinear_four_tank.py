"""CasADi four-tank dynamics in absolute mass (g), flow (cm³/s) and level (cm)."""
import casadi as ca

from common.four_tank_models import GRAVITY, RHO, TANK_AREA, TS_DEFAULT, routing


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
    def __init__(self, Ts=TS_DEFAULT, substeps=4):
        self.Ts = Ts
        self.substeps = substeps
        m = ca.SX.sym("mass", 4)
        u = ca.SX.sym("pump", 2)
        d = ca.SX.sym("inflow", 2)
        a = ca.SX.sym("outlet_area", 4)
        h = m / (RHO * TANK_AREA)
        # Finite derivative at an empty tank and exactly zero outflow there.
        root_h = ca.fmax(h, 0) / ca.sqrt(ca.fmax(h, 1e-8))
        q = a * ca.sqrt(2 * GRAVITY) * root_h
        drains, pumps, inflows = map(ca.DM, routing())
        dm = RHO * (drains @ q + pumps @ u + inflows @ d)
        args = [m, u, d, a]
        self.drift = ca.Function("drift", args, [dm])
        self.jacobian = ca.Function("jacobian_drift", args, [
            ca.jacobian(dm, m), ca.jacobian(dm, u), ca.jacobian(dm, d)])
        self.levels = ca.Function("levels", [m], [h])
        self.measurement = ca.Function("measurement", [m], [h[:2]])
        self.step = ca.Function("mass_step", args, [
            rk4(lambda x: self.drift(x, u, d, a), m, Ts, substeps)])
