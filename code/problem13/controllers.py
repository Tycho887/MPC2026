"""The two Problem 13 bills, in DKK, on the common MPC prediction models."""
import casadi as ca
import numpy as np

from common.MPC import CondensedHorizon, QuadraticProgram, SoftOutputConstraint
from common.NMPC import ShootingProblem


class LinearEMPC(CondensedHorizon):
    def __init__(self, model, market, fee):
        self.market = market
        super().__init__(model, market.N)
        # Solve in units of the base fee so tiny lab-scale bills retain precision.
        self.scale = market.base_fee
        zeros = np.zeros((2, 2))
        weight = np.sqrt(2 * fee / self.scale) * np.eye(2)
        band = SoftOutputConstraint(market.low - model.z_s, market.high - model.z_s,
                                    weight, zeros, weight, zeros)
        n = 2 * market.N
        self.qp = qp = QuadraticProgram(np.zeros((n, n)), np.zeros(n))
        self.add_constraints(qp, market.limits, band)
        for name, cap in (("S", market.low - market.floor), ("T", market.ceiling - market.high)):
            qp.set_bounds(name, np.zeros(2*market.N), np.tile(cap, market.N))
        self.h0 = np.tile(model.z_s, market.N)
        self.q0 = np.tile(market.nominal_outflow, market.N)

    def assemble(self, x_dev, w_hat, previous, prices):
        """Condense the second-order Torricelli bill in absolute successor heights."""
        market = self.market
        qp = self.qp
        prices = np.asarray(prices, dtype=float)
        if prices.shape != (market.N + 1,) or not np.isfinite(prices).all():
            raise ValueError("Expected N+1 finite spot prices")
        qp.invalidate_cache()
        free = self.Phi_x @ x_dev + self.Phi_w @ w_hat
        self.update_bounds(qp, free, previous - market.u0)
        pump = np.repeat(prices[:-1], 2) * market.energy / market.eta
        sell = np.repeat(prices[1:], 2) * market.energy * market.eta
        # q(h) ≈ 3q0/8 + 3q0 h/(4h0) - q0 h²/(8h0²).
        curvature = np.maximum(sell, 0) * self.q0 / (4*self.h0**2)
        slope = -sell * 3*self.q0 / (4*self.h0)
        h_free = self.h0 + free
        U = qp.var_blocks["U"]
        qp.H[U, U] = self.Gamma.T @ (curvature[:, None] * self.Gamma) / self.scale
        qp.g[U] = (pump + self.Gamma.T @ (curvature * h_free + slope)) / self.scale
        qp.rho = (pump @ np.tile(market.u0, market.N) - sell @ (3*self.q0/8)
                  + slope @ h_free + 0.5 * curvature @ h_free**2) / self.scale
        return h_free

    def solve(self, x_dev, w_hat, previous, prices):
        market = self.market
        h_free = self.assemble(x_dev, w_hat, previous, prices)
        qp = self.qp
        # Zero-price stages can have zero curvature. DAQP supports convex PSD bills.
        qp.precondition(reg=0.0)
        x, blocks = qp.solve()
        U = blocks["U"]
        levels = (h_free + self.Gamma @ U).reshape(-1, 2).T
        pumps = U.reshape(-1, 2).T + market.u0[:, None]
        bill = self.scale * (0.5 * x @ qp.H @ x + qp.g @ x + qp.rho)
        return pumps, levels, bill


class NonlinearEMPC(ShootingProblem):
    def __init__(self, model, market, fee):
        super().__init__(model, market.N, market.limits, market.u0)
        self.prices = self.opti.parameter(1, market.N+1)
        self.opti.subject_to(self.opti.bounded(np.tile(market.floor, market.N), ca.vec(self.levels),
                                               np.tile(market.ceiling, market.N)))
        lower, upper = self.soft_band(market.low, market.high)
        discharge = model.outflow(self.mass[:, 1:], self.hydraulic)[:2, :]
        purchase = market.energy / market.eta * ca.dot(self.prices[:, :-1], ca.sum1(self.u))
        revenue = market.energy * market.eta * ca.dot(self.prices[:, 1:], ca.sum1(discharge))
        self.bill = purchase - revenue + fee * (ca.sumsqr(lower) + ca.sumsqr(upper))
        self.opti.minimize(self.bill / market.base_fee)

    def solve(self, mass, disturbance, previous, prices, hydraulic):
        self.opti.set_value(self.prices, np.asarray(prices).reshape(1, self.N+1))
        return self._solve(mass, disturbance, previous, hydraulic)
