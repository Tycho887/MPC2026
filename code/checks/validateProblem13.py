"""Check the economic objectives and reconcile the saved MATLAB comparison."""
import argparse
import csv
from pathlib import Path
import sys

import casadi as ca
import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from common.mpc_experiment import Experiment
from common.nonlinear_four_tank import FourTankModel
from problem13.controllers import LinearEMPC, NonlinearEMPC
from problem13.economics import Market


def check_controllers(exp, m):
    np.testing.assert_array_equal(m.prices(23, 2), m.day[[23, 0, 1]])
    np.testing.assert_array_equal(m.prices(167, m.N), m.prices(23, m.N))
    m.N = 8  # small enough to inspect the full QP explicitly
    model = next(d.model for d in exp.designs if d.label == "P5 analytic + offset-free")
    linear = LinearEMPC(model, m, m.base_fee)
    x = np.array([165., -190., 82., -74., 6., -2.])
    w = np.zeros(model.nw)
    previous = m.u0 + [25., -45.]
    prices = m.prices(14, m.N)
    qp = linear.qp
    U = np.linspace(-20, 30, m.N*2)
    for scenario in (prices, np.r_[prices[:4], -prices[4:]], prices[::-1]):
        free = linear.assemble(x, w, previous, scenario)
        linear_H = qp.H.copy()
        levels = (free + linear.Gamma @ U).reshape(-1, 2).T
        height_ratio = levels / m.nominal_height[:, None]
        sell = scenario[None, 1:]
        discharge_value = m.nominal_outflow[:, None] * (
            sell*(3/8 + 3*height_ratio/4) - np.maximum(sell, 0)*height_ratio**2/8)
        pump = m.u0[:, None] + U.reshape(-1, 2).T
        for slack in (0, 1, 2):
            lower = np.zeros_like(U)
            upper = lower.copy()
            lower[0], upper[-1] = slack, slack
            decision = np.r_[U, lower, upper]
            direct = (m.energy/m.eta * np.sum(scenario[:-1]*pump)
                      - m.energy*m.eta * discharge_value.sum() + m.base_fee*2*slack**2)
            np.testing.assert_allclose(linear.scale*(decision @ linear_H @ decision / 2
                                                     + qp.g @ decision + qp.rho), direct, atol=1e-14)
        optimal, heights, bill = linear.solve(x, w, previous, scenario)
        assert abs(optimal[:, 0]-previous).max() <= m.ramp+1e-5
        np.testing.assert_allclose(np.linalg.eigvalsh(linear_H).clip(max=0), 0, atol=1e-12)
        # Compare the online update on a reused controller to fresh solver data.
        fresh = LinearEMPC(model, m, m.base_fee).solve(x, w, previous, scenario)
        np.testing.assert_allclose(bill, fresh[2], atol=1e-10)
        np.testing.assert_allclose(heights, fresh[1], atol=1e-6)

    physical = exp.settings["fourtank_constants"]
    nl_model = FourTankModel(m.Ts, physical=physical)
    nl = NonlinearEMPC(nl_model, m, m.base_fee)
    p = np.r_[physical["a"], physical["gamma"]]
    bill_at = ca.Function("bill_at", [nl.u, nl.mass, nl.hydraulic, nl.prices, *nl.slacks], [nl.bill])
    pumps = np.tile(previous[:, None], (1, m.N))
    mass = np.tile(exp.op["x"][:, None], (1, m.N+1))
    for depth in (0, 1, 2):
        mass[:2, 1:] = nl_model.mass_per_cm[:2, None] * np.array([[m.low-depth], [m.high+depth]])
        h = np.asarray(nl_model.measurement(mass[:, 1:]))
        lower, upper = np.maximum(m.low-h, 0), np.maximum(h-m.high, 0)
        discharge = np.asarray(nl_model.outflow(mass[:, 1:], p))[:2]
        settled = m.settle(pumps, discharge, h, prices, m.base_fee)
        np.testing.assert_allclose(settled["regulation"], 2*m.base_fee*depth**2, atol=1e-14)
        np.testing.assert_allclose(float(bill_at(pumps, mass, p, prices[None, :], lower, upper)),
                                   -settled["earnings"].sum(), atol=1e-14)
    sol = nl.solve(exp.op["x"], exp.op["d"], previous, prices, p)
    assert np.abs(sol.first_move-previous).max() <= m.ramp+1e-6
    assert sol.max_continuity_residual < 1e-6
    print("QP condensation, forecast updates, rollover, monetary slack charges and shooting checks passed.")


def check_results(folder, exp, m):
    cfg = exp.settings["problem_13"]
    with (folder/"tariff_sweep.csv").open() as stream:
        sweep = list(csv.DictReader(stream))
    with (folder/"bills.csv").open() as stream:
        bills = list(csv.DictReader(stream))
    expected_policies = {"Linear EMPC", "Nonlinear EMPC", "Constant pumps"}
    assert {float(r["multiplier"]) for r in sweep} == set(cfg["fee_multipliers"])
    for multiplier in cfg["fee_multipliers"]:
        group = [r["policy"] for r in sweep if float(r["multiplier"]) == multiplier]
        assert len(group) == 3 and set(group) == expected_policies
    qualify = {}
    for row in sweep:
        if row["policy"] != "Constant pumps":
            qualify.setdefault(float(row["multiplier"]), []).append(
                row["bounds_ok"] == "True" and float(row["max_excursion_cm"]) <= cfg["excursion_target_cm"]
                and float(row["offpeak_L_per_hour"]) > float(row["peak_L_per_hour"]))
    selected = min(k for k, passed in qualify.items() if len(passed) == 2 and all(passed))
    with np.load(folder/"closed_loop.npz") as r:
        assert selected == r["fee_multiplier"]
        np.testing.assert_allclose(r["base_fee"]*selected, r["fee"])
        assert list(r["policy"]) == [row["policy"] for row in bills]
        np.testing.assert_array_equal(r["price"], m.prices(0, m.T))
        assert r["status"].shape == (2, m.T) and (r["status"][0] == "Optimal").all()
        assert set(r["status"][1]) <= {"Solve_Succeeded", "Solved_To_Acceptable_Level"}
        assert np.isfinite(r["solve_seconds"]).all() and np.max(r["residual"]) < 1e-6
        measurement_error = r["measurement"] - r["level"]
        np.testing.assert_allclose(measurement_error[1:], np.repeat(measurement_error[:1], 2, axis=0),
                                   atol=1e-10)
        c = exp.settings["fourtank_constants"]
        all_levels = r["mass"] / (r["density"] * np.asarray(c["A"])[None, :, None])
        assert all_levels.min() >= 0 and all_levels.max() <= max(c["z_max"])
        np.testing.assert_allclose(all_levels[:, :2], r["level"])
        for i, row in enumerate(bills):
            u, h, prices = r["pump"][i], r["level"][i, :, 1:], r["price"]
            q = np.sqrt(2*c["g"]*h) * np.array(c["a"][:2])[:, None]
            np.testing.assert_allclose(q, r["outflow"][i, :, 1:])
            purchase = prices[:-1]*m.Ts*1e-6*u.sum(axis=0)*m.kwh_per_m3/m.eta
            revenue = prices[1:]*m.Ts*1e-6*q.sum(axis=0)*m.kwh_per_m3*m.eta
            regulation = r["fee"]*np.sum(np.maximum(0, np.maximum(m.low-h, h-m.high))**2, axis=0)
            for key, expected in (("purchase", purchase), ("revenue", revenue), ("regulation", regulation),
                                  ("earnings", revenue-purchase-regulation)):
                np.testing.assert_allclose(r[key][i], expected, atol=1e-14)
                np.testing.assert_allclose(float(row[key+"_DKK"]), expected.sum(), atol=1e-12)
        np.testing.assert_array_equal(r["pump"][2], np.tile(m.u0[:, None], (1, m.T)))
    print(f"Selected {selected:g}× fee, matched MATLAB noise, physical levels and all three bills verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    exp = Experiment()
    check_controllers(exp, Market(exp))
    if args.results:
        check_results(args.results, exp, Market(exp))
