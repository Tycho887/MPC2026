"""Replay the MATLAB records for Problems 2, 3 and 6 through the Python adapter."""
from pathlib import Path
import sys

import matlab.engine
import numpy as np

code = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(code))
from common.matlab2python import MatlabPlant


def main():
    with matlab.engine.start_matlab() as engine:
        for n in (2, 3, 6):
            data = code / f"problem{n:02d}/results/experiment.mat"
            engine.workspace["matPath"] = str(data)
            engine.eval(f"data{n} = load(matPath);", nargout=0)
        for j, model in enumerate(("deterministic", "held", "sde"), 1):
            run = engine.eval(f"data2.result.runs{{{j}}}")
            plant = MatlabPlant(engine, model)
            y, z = plant.measure()
            np.testing.assert_allclose(y, np.asarray(run["y"])[:, 0])
            for k, u in enumerate(np.asarray(run["u"]).T[:-1], 1):
                y, z = plant.step(u)
                np.testing.assert_allclose(y, np.asarray(run["y"])[:, k], atol=1e-10)
                np.testing.assert_allclose(z, np.asarray(run["z"])[:, k], atol=1e-10)
        read = lambda expr: np.asarray(engine.eval("data3.result." + expr))
        ref, pumps, W = read("reference"), read("P.u"), read("W")
        kp = np.array([float(engine.eval(f"data3.result.P.K{{{i}}}.D")) for i in (1, 2)])
        u0 = read("config.op.u").ravel()
        lo, hi = read("config.p.u_min").ravel(), read("config.p.u_max").ravel()
        plant = MatlabPlant(engine, "held")
        y, _ = plant.measure()
        measurements = read("P.y")
        for k in range(pumps.shape[1]):
            applied = np.clip(u0 + W @ (kp * (ref[:, k] - y)), lo, hi)
            np.testing.assert_allclose(applied, pumps[:, k], atol=1e-9)
            y, _ = plant.step(applied)
            np.testing.assert_allclose(y, measurements[:, k+1], atol=1e-10)
        for kind, truth in (("linear_sde", "Linear"), ("sde", "Nonlinear")):
            record = "data6.result.sde.with_steps." + truth
            bias = np.asarray(engine.eval(record + ".bias"))
            plant = MatlabPlant(engine, kind, bias=bias)
            y_ref = np.asarray(engine.eval(record + ".y"))
            z_ref = np.asarray(engine.eval(record + ".z"))
            pumps = np.asarray(engine.eval("data6.result.config.u"))
            paired = MatlabPlant(engine, kind, bias=bias)
            constant_pumps = MatlabPlant(engine, kind, bias=bias)
            y, z = plant.measure()
            for k in range(y_ref.shape[1]):
                np.testing.assert_allclose(y, y_ref[:, k], atol=1e-10, rtol=0)
                np.testing.assert_allclose(z, z_ref[:, k], atol=1e-10, rtol=0)
                if k+1 < y_ref.shape[1]:
                    y, z = plant.step(pumps[:, k])
                    y0, z0 = constant_pumps.step(u0)
                    ys, zs = paired.step(np.column_stack((pumps[:, k], u0)))
                    np.testing.assert_allclose(ys, np.column_stack((y, y0)), atol=1e-10, rtol=0)
                    np.testing.assert_allclose(zs, np.column_stack((z, z0)), atol=1e-10, rtol=0)
    print("Problem 2, 3 and both Problem 6 SDE replays agree.")


if __name__ == "__main__":
    main()
