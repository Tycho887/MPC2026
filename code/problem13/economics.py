"""Market clock, tariff and settlement in Danish kroner."""
import numpy as np

from common.MPC import InputConstraints


class Market:
    def __init__(self, exp):
        cfg = exp.settings["problem_13"]
        plant = exp.settings["fourtank_constants"]
        self.N = cfg["horizon_hours"]
        self.T = cfg["simulation_hours"]
        self.Ts = exp.Ts
        self.eta = cfg["efficiency"]
        self.m3_per_flow = self.Ts * 1e-6  # one held cm³/s for one lab sample
        self.kwh_per_m3 = (plant["rho"] * 1000 * plant["g"] / 100
                           * cfg["equivalent_head_m"] / 3.6e6)
        self.energy = self.kwh_per_m3 * self.m3_per_flow
        self.low, self.high = cfg["regulated_band_cm"]
        self.floor, self.ceiling = np.array(plant["z_min"][:2]), np.array(plant["z_max"][:2])
        self.ramp = cfg["pump_ramp"]
        self.u0 = exp.op["u"].astype(float)
        self.limits = InputConstraints(exp.pump_limits[:, 0] - self.u0,
                                       exp.pump_limits[:, 1] - self.u0,
                                       -np.full(2, self.ramp), np.full(2, self.ramp))
        self.nominal_height = exp.op["z"].astype(float)
        self.nominal_outflow = np.array(plant["a"][:2]) * np.sqrt(2 * plant["g"] * self.nominal_height)
        schedule = cfg["tariff"]
        hours = np.array([row["hour"] for row in schedule])
        if hours[0] != 0 or np.any(np.diff(hours) <= 0) or hours[-1] >= 24:
            raise ValueError("Tariff must start at midnight and increase through the day")
        prices = np.array([row["price"] for row in schedule])
        self.day = prices[np.searchsorted(hours, np.arange(24), side="right") - 1]
        margin = self.eta * max(prices) - min(prices) / self.eta
        # Value of one centimetre in one lower tank, sold at peak after buying off-peak.
        self.base_fee = plant["A"][0] * 1e-6 * self.kwh_per_m3 * margin
        if self.base_fee <= 0:
            raise ValueError("The tariff needs a positive round-trip margin for this fee sweep")

    def prices(self, start, stages):
        return self.day[np.arange(start, start + stages + 1) % 24]

    def violation(self, height):
        return np.maximum(np.maximum(self.low - height, height - self.high), 0)

    def settle(self, pumps, outflows, heights, prices, fee):
        """One value per interval; heights/outflows are the true successor nodes."""
        purchase = self.energy / self.eta * prices[:-1] * pumps.sum(axis=0)
        revenue = self.energy * self.eta * prices[1:] * outflows.sum(axis=0)
        regulation = fee * (self.violation(heights)**2).sum(axis=0)
        return dict(purchase=purchase, revenue=revenue, regulation=regulation,
                    earnings=revenue - purchase - regulation)
