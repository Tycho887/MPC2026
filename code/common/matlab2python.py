"""Problem 2 nonlinear plants for Python closed-loop simulations (MATLAB Engine)."""
from pathlib import Path

import matlab
import matlab.engine
import numpy as np


class MatlabPlant:
    """Use with a running MATLAB engine. measure/step return (measurement, true level).

    All pump and disturbance inputs are absolute flows in cm³/s. The optional
    bias is added to the two nominal inflows and may be changed between steps.
    """

    functions = {
        "deterministic": "deterministic_plant",
        "held": "stochastic_zoh_plant",
        "sde": "stochastic_sde_plant",
    }

    def __init__(self, engine, model="held", *, seed=None, bias=(0, 0)):
        self.engine = engine
        self.function = getattr(engine, self.functions[model])
        engine.addpath(str(Path(__file__).resolve().parent), nargout=0)
        c = engine.experimentConfig()
        settings = c["problem_2"]
        if seed is not None:
            settings["seed"] = float(seed)
        # Use MATLAB's draws for exact replay of the corresponding chapter run.
        noise = engine.experimentNoise({"problem_2": settings, "t": c["t"],
                                        "substeps": c["substeps"]})
        self.config = {"p": c["p"], "problem_2": settings, "substeps": c["substeps"]}
        self.process = np.asarray(noise["sde" if model == "sde" else "held"])
        self.sensor = np.asarray(noise["v"])
        self.x = c["op"]["x"]
        self.d0 = np.asarray(c["op"]["d"]).reshape(2)
        self.bias = np.asarray(bias, dtype=float).reshape(2)
        self.z = np.asarray(c["op"]["z"]).reshape(2)
        self.y = self.z.copy()
        if model != "deterministic":
            self.y += settings["sensor_sd"] * self.sensor[:, 0]
        self.k = 0

    def measure(self):
        return self.y.copy(), self.z.copy()

    def step(self, u):
        if self.k + 1 >= self.sensor.shape[1]:
            raise IndexError("Plant rollout exceeds the duration in experiments.yaml")
        w = self.process[..., self.k].reshape(2, -1)
        x, y, z = self.function(
            self.x, matlab.double(np.asarray(u).reshape(2, 1)),
            matlab.double((self.d0 + self.bias).reshape(2, 1)), self.config,
            matlab.double(w), matlab.double(self.sensor[:, self.k + 1:self.k + 2]),
            nargout=3,
        )
        self.x, self.y, self.z = x, np.asarray(y).reshape(2), np.asarray(z).reshape(2)
        self.k += 1
        return self.measure()
