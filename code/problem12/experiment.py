"""Shared stochastic experiment and filter initialization for Problem 12."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.four_tank_models import D0, OUTLET_AREA, RHO, TANK_AREA, U0, steady_state


RESULTS = Path(__file__).resolve().parent / "results"
# a1..a4 [cm²], continuous flow diffusion [cm³/s^(3/2)], sensor std [cm].
TRUE_PARAMETERS = np.array([OUTLET_AREA] * 4 + [0.4, 0.2])
# Initial levels inferred from uncertain outlet areas: 5 cm lower / 2 cm
# upper standard deviation. Express their variances in mass coordinates.
P0 = np.diag(np.r_[RHO * TANK_AREA * np.array([5, 5, 2, 2]), [5, 5]]**2)


@dataclass
class Experiment:
    t: np.ndarray   # T+1 measurement times
    u: np.ndarray   # (2,T) applied pump flows
    x: np.ndarray   # (6,T+1) true masses and inflows
    y: np.ndarray   # (2,T+1) noisy lower tank levels


def simulate(model, intervals, seed, sim_substeps=20):
    """Independently held pump excitations and Euler–Maruyama inflow diffusion."""
    rng = np.random.default_rng(seed)
    areas = TRUE_PARAMETERS[:4]
    sigma_d, sigma_y = TRUE_PARAMETERS[4:]
    dt = model.Ts / sim_substeps
    u = np.empty((2, intervals))
    for ch in range(2):
        start = 0
        while start < intervals:
            stop = start + rng.integers(8, 25)
            u[ch, start:stop] = U0[ch] + rng.uniform(-100.0, 100.0)
            start = stop

    x = np.empty((6, intervals + 1))
    x[:, 0] = np.r_[steady_state().m, D0]
    for k in range(intervals):
        m, d = x[:4, k], x[4:, k]
        for _ in range(sim_substeps):
            dm = np.asarray(model.drift(m, u[:, k], d, areas)).ravel()
            m = np.maximum(m + dt * dm, 0.0)
            d = d + sigma_d * np.sqrt(dt) * rng.standard_normal(2)
        x[:, k + 1] = np.r_[m, d]
    y = np.asarray(model.measurement(x[:4])) + rng.normal(0.0, sigma_y, (2, intervals + 1))
    return Experiment(np.arange(intervals + 1) * model.Ts, u, x, y)


def estimate(ekf, data, parameters):
    """Initialize from the known equilibrium flows using the candidate areas."""
    areas = parameters[:4]
    x0 = np.r_[steady_state(outlet_areas=areas).m, D0]
    return ekf.run(data.u, data.y, x0, P0, areas, *parameters[4:])
