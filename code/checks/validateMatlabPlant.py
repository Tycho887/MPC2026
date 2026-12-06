"""Replay Problem 2 and the Problem 3 P feedback loop through MATLAB Engine."""
from pathlib import Path
import sys

import matlab.engine
import numpy as np

code = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(code))
from common.matlab2python import MatlabPlant


def main():
    with matlab.engine.start_matlab() as engine:
        for n in (2, 3):
            data = code / f"problem{n:02d}/results/experiment.mat"
            engine.workspace["matPath"] = str(data)
            engine.eval(f"data{n} = load(matPath);", nargout=0)
        for j, model in enumerate(MatlabPlant.functions, 1):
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
    print("All three open-loop replays and the measured-feedback rollout agree.")


if __name__ == "__main__":
    main()
