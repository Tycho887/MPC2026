"""Bound-constrained direct multiple shooting for the modified four-tank system."""
from dataclasses import dataclass

import casadi as ca
import numpy as np

from common.MPC import RegulatorSpec, _tile_horizon
from common.four_tank_models import U0
from common.nonlinear_four_tank import FourTankModel


@dataclass
class HorizonSolution:
    first_move: np.ndarray
    u: np.ndarray         # (2,N) absolute pump flows
    mass: np.ndarray      # (4,N+1) shooting nodes
    levels: np.ndarray    # (2,N+1) lower levels
    status: str
    max_continuity_residual: float  # grams
    lower_slack: np.ndarray | None = None
    upper_slack: np.ndarray | None = None


class ShootingProblem:
    """Direct multiple shooting in absolute masses and pump flows."""
    def __init__(self, model: FourTankModel, N, limits, u_nominal):
        self.model = model
        self.last_solution = None
        self.N = N
        self.opti = opti = ca.Opti()
        self.mass = opti.variable(4, N + 1)
        self.u = opti.variable(2, N)
        self.initial = opti.parameter(4)
        self.disturbance = opti.parameter(2)
        self.hydraulic = opti.parameter(model.step.size1_in(3))
        self.previous = opti.parameter(2)
        opti.subject_to(self.mass[:, 0] == self.initial)
        opti.subject_to(self.mass[:, 1:] == model.step(
            self.mass[:, :-1], self.u, self.disturbance, self.hydraulic))
        lower = u_nominal + _tile_horizon(limits.u_min, 2, N).reshape(N, 2)
        upper = u_nominal + _tile_horizon(limits.u_max, 2, N).reshape(N, 2)
        opti.subject_to(opti.bounded(lower.ravel(), ca.vec(self.u), upper.ravel()))
        self.moves = self.u - ca.horzcat(self.previous, self.u[:, :-1])
        if (limits.du_min is None) != (limits.du_max is None):
            raise ValueError("Both pump rate bounds are required")
        if limits.du_min is not None:
            opti.subject_to(opti.bounded(_tile_horizon(limits.du_min, 2, N),
                                         ca.vec(self.moves), _tile_horizon(limits.du_max, 2, N)))
        self.levels = model.measurement(self.mass[:, 1:])
        self.slacks = ()
        opti.solver("ipopt", {"print_time": False},
                    {"print_level": 0, "sb": "yes", "tol": 1e-8, "bound_relax_factor": 0})

    def soft_band(self, lower, upper):
        s, t = self.opti.variable(2, self.N), self.opti.variable(2, self.N)
        self.slacks = (s, t)
        for slack in self.slacks:
            self.opti.subject_to(ca.vec(slack) >= 0)
        self.opti.subject_to(ca.vec(self.levels + s - lower) >= 0)
        self.opti.subject_to(ca.vec(self.levels - t - upper) <= 0)
        return s, t

    def _solve(self, mass, disturbance, u_prev, outlet_areas):
        opti = self.opti
        for key, value in ((self.initial, mass), (self.disturbance, disturbance),
                           (self.previous, u_prev), (self.hydraulic, outlet_areas)):
            opti.set_value(key, value)
        last = self.last_solution
        if last is None:
            opti.set_initial(self.u, np.tile(np.reshape(u_prev, (2, 1)), (1, self.N)))
            opti.set_initial(self.mass, np.tile(np.reshape(mass, (4, 1)), (1, self.N + 1)))
        else:
            opti.set_initial(self.u, np.column_stack((last.u[:, 1:], last.u[:, -1])))
            opti.set_initial(self.mass, np.column_stack((mass, last.mass[:, 2:], last.mass[:, -1])))
            for var, values in zip(self.slacks, (last.lower_slack, last.upper_slack)):
                opti.set_initial(var, np.column_stack((values[:, 1:], values[:, -1])))
        solution = opti.solve()
        u = solution.value(self.u).reshape(2, self.N)
        nodes = solution.value(self.mass)
        next_mass = np.asarray(self.model.step(nodes[:, :-1], u, disturbance, outlet_areas))
        residual = float(np.max(np.abs(nodes[:, 1:] - next_mass)))
        levels = np.asarray(self.model.measurement(nodes))
        slacks = [solution.value(var).reshape(2, self.N) for var in self.slacks]
        self.last_solution = HorizonSolution(u[:, 0].copy(), u, nodes, levels,
                                            solution.stats()["return_status"], residual, *slacks)
        return self.last_solution


class NMPC(ShootingProblem):
    """Problem 12 tracking objective and its level-reference interface."""
    def __init__(self, model: FourTankModel, spec: RegulatorSpec, *, u_nominal=U0, z_nominal=None):
        if spec.input_constraints is None:
            raise ValueError("NMPC requires pump box constraints")
        super().__init__(model, spec.N, spec.input_constraints, u_nominal)
        self.reference = self.opti.parameter(2, self.N)
        cost = (ca.sumsqr(spec.Wz @ (self.levels - self.reference))
                + ca.sumsqr(spec.Wu @ (self.u - ca.DM(u_nominal)))
                + ca.sumsqr(spec.Wdu @ self.moves)) / 2
        band = spec.soft_output_constraints
        if band is not None:
            if not band.relative_to_reference and z_nominal is None:
                raise ValueError("Equilibrium heights are required for deviation bounds")
            center = self.reference if band.relative_to_reference else np.reshape(z_nominal, (2, 1))
            low = _tile_horizon(band.r_min, 2, self.N).reshape(self.N, 2).T
            high = _tile_horizon(band.r_max, 2, self.N).reshape(self.N, 2).T
            s, t = self.soft_band(center + low, center + high)
            for slack, l1, l2 in ((s, band.lower_l1, band.lower_l2), (t, band.upper_l1, band.upper_l2)):
                cost += ca.sum1(ca.vec(l1 @ slack)) + ca.sumsqr(l2 @ slack)/2
        self.opti.minimize(cost)

    def solve(self, mass, disturbance, u_prev, reference, outlet_areas):
        """Track reference[:,j] at node j+1, keeping the estimated inflow held."""
        reference = np.asarray(reference, dtype=float)
        if reference.shape == (2,):
            reference = np.tile(reference[:, None], (1, self.N))
        if reference.shape != (2, self.N):
            raise ValueError("Expected a level reference (2,) or (2,N)")
        self.opti.set_value(self.reference, reference)
        return self._solve(mass, disturbance, u_prev, outlet_areas)
