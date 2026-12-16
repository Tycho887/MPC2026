"""Paired measurement-feedback economic MPC on the MATLAB four-tank SDE."""
from time import perf_counter

import numpy as np

from common.CDEKF import CDEKF
from common.MPC import StationaryKalmanFilter
from common.matlab2python import MatlabPlant
from common.nonlinear_four_tank import FourTankModel
from problem12.identification import prior
from problem13.controllers import LinearEMPC, NonlinearEMPC


POLICIES = ("Linear EMPC", "Nonlinear EMPC", "Constant pumps")


def check_horizon(market, pumps, heights, previous):
    moves = np.diff(np.column_stack((previous, pumps)), axis=1)
    excess = max(np.max(np.abs(moves)) - market.ramp,
                 np.max((market.u0 + market.limits.u_min)[:, None] - pumps),
                 np.max(pumps - (market.u0 + market.limits.u_max)[:, None]),
                 np.max(market.floor[:, None] - heights), np.max(heights - market.ceiling[:, None]))
    if not np.isfinite(excess) or excess > 1e-5:
        raise ValueError(f"Predicted pump, ramp or height bound exceeded by {excess:g}")


def simulate(engine, exp, market, params, multiplier):
    """Run three policies with common initial data and paired random draws.

    Trajectory arrays have policy, channel, and sample axes. Only the first
    measurement is common. Settlement uses each policy's successor levels and
    outlet flows, with the market price at that successor hour.
    """
    fee = market.base_fee * multiplier
    cfg = exp.settings["problem_13"]
    seed = cfg["seed"]
    plant = MatlabPlant(engine, "sde", seed=seed, bias=exp.bias)
    physical = exp.settings["fourtank_constants"]
    model = FourTankModel(market.Ts, physical=physical)
    analytical = next(d.model for d in exp.designs if d.label == "P5 analytic + offset-free")
    kf = StationaryKalmanFilter(analytical)
    noise = exp.settings["problem_6"]
    ekf = CDEKF(model, bias_diffusion=noise["bias_walk_sd"]/np.sqrt(market.Ts))
    d0 = exp.op["d"].astype(float)
    state = prior(model, market.u0, d0, params)
    cov = np.diag([noise["mass_prior_sd"]**2]*4 + [noise["bias_prior_sd"]**2]*2)
    linear = LinearEMPC(analytical, market, fee)
    nonlinear = NonlinearEMPC(model, market, fee)
    previous = np.tile(market.u0[:, None], (1, 3))
    T = market.T
    data = dict(policy=POLICIES, seed=seed, lab_seconds=market.Ts*np.arange(T+1),
                market_hours=np.arange(T+1), price=market.prices(0, T), fee=fee,
                fee_multiplier=multiplier, base_fee=market.base_fee, efficiency=market.eta,
                energy_kwh_per_m3=market.kwh_per_m3, m3_per_flow=market.m3_per_flow,
                band=[market.low, market.high], physical_bounds=np.stack((market.floor, market.ceiling)),
                ramp=market.ramp, pump_min=market.u0+market.limits.u_min, pump_max=market.u0+market.limits.u_max,
                nominal_pumps=market.u0, density=physical["rho"], fitted_parameters=params,
                mean_inflow=d0[:, None]+exp.bias[:, :T],
                mass=np.empty((3, 4, T+1)), level=np.empty((3, 2, T+1)),
                measurement=np.empty((3, 2, T+1)), outflow=np.empty((3, 2, T+1)),
                estimate=np.empty((2, 6, T+1)), pump=np.empty((3, 2, T)),
                bill_forecast=np.empty((2, T)), solve_seconds=np.empty((2, T)),
                residual=np.empty(T), status=np.empty((2, T), dtype="U32"))
    y, _ = plant.measure()
    truth = np.r_[physical["a"], physical["gamma"]]
    for k in range(T+1):
        mass = np.broadcast_to(np.asarray(plant.x).reshape(4, -1), (4, 3))
        measurements = np.broadcast_to(np.asarray(y).reshape(2, -1), (2, 3))
        data["mass"][:, :, k] = mass.T
        data["measurement"][:, :, k] = measurements.T
        data["level"][:, :, k] = np.asarray(model.measurement(mass)).T
        data["outflow"][:, :, k] = np.asarray(model.outflow(mass, truth))[:2].T
        x_dev, w, _ = kf.correct(measurements[:, 0] - analytical.y_s)
        state, cov, _, _ = ekf.correct(state, cov, measurements[:, 1], params[7])
        data["estimate"][0, :, k] = x_dev + analytical.x_s + np.r_[np.zeros(4), d0]
        data["estimate"][1, :, k] = state
        if k == T:
            break
        prices = market.prices(k, market.N)
        start = perf_counter()
        try:
            pumps, levels, bill = linear.solve(x_dev, w, previous[:, 0], prices)
            check_horizon(market, pumps, levels, previous[:, 0])
            middle = perf_counter()
            sol = nonlinear.solve(state[:4], state[4:], previous[:, 1], prices, params[:6])
            check_horizon(market, sol.u, sol.levels[:, 1:], previous[:, 1])
        except (RuntimeError, ValueError) as err:
            raise RuntimeError(f"Fee {multiplier:g}×, market hour {k}: {err}") from err
        data["solve_seconds"][:, k] = middle-start, perf_counter()-middle
        data["status"][:, k] = "Optimal", sol.status
        data["bill_forecast"][:, k] = bill, nonlinear.opti.value(nonlinear.bill)
        data["residual"][k] = sol.max_continuity_residual
        if sol.max_continuity_residual > 1e-6:
            raise ValueError(f"NMPC continuity residual at hour {k}: {sol.max_continuity_residual}")
        previous = np.column_stack((pumps[:, 0], sol.first_move, market.u0))
        data["pump"][:, :, k] = previous.T
        kf.predict(previous[:, 0] - market.u0)
        state, cov = ekf.predict(state, cov, previous[:, 1], params[:6], params[6])
        y, _ = plant.step(previous)
    for i in range(3):
        ledger = market.settle(data["pump"][i], data["outflow"][i, :, 1:], data["level"][i, :, 1:],
                          data["price"], fee)
        for key, values in ledger.items():
            if key not in data:
                data[key] = np.empty((3, T))
            data[key][i] = values
    return data


def summarize(data):
    rows = []
    prices = data["price"][:-1]
    low, high = data["band"]
    for i, name in enumerate(data["policy"]):
        h = data["level"][i, :, 1:]
        violation = np.maximum(0, np.maximum(low-h, h-high))
        floor, ceiling = data["physical_bounds"]
        pump = data["pump"][i]
        moves = np.diff(np.column_stack((data["nominal_pumps"], pump)), axis=1)
        bounds_ok = (np.all(h >= floor[:, None]-1e-5) and np.all(h <= ceiling[:, None]+1e-5)
                     and np.all(pump >= data["pump_min"][:, None]-1e-5)
                     and np.all(pump <= data["pump_max"][:, None]+1e-5)
                     and np.max(abs(moves)) <= data["ramp"]+1e-5)
        volume = pump.sum(axis=0) * data["m3_per_flow"] * 1000
        stored = data["mass"][i].sum(axis=0) / data["density"] / 1000
        rows.append(dict(policy=str(name), multiplier=float(data["fee_multiplier"]),
                         fee_DKK_per_cm2_hour=float(data["fee"]),
                         **{key+"_DKK": data[key][i].sum()
                            for key in ("purchase", "revenue", "regulation", "earnings")},
                         offpeak_L_per_hour=volume[prices == min(prices)].mean(),
                         peak_L_per_hour=volume[prices == max(prices)].mean(),
                         max_excursion_cm=violation.max(), hours_outside=(violation.max(axis=0)>0).sum(),
                         final_storage_L=stored[-1], storage_change_L=stored[-1]-stored[0],
                         bounds_ok=bool(bounds_ok)))
    return rows
