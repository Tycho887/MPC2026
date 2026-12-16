"""Four-tank linear MPC experiments using the numeric Problem 6 model export."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import loadmat

from common.MPC import InputConstraints, MPCController, NormalForm, RegulatorSpec, SoftOutputConstraint
from common.plotting import plot_predictions
from common.report_export import publish

CODE = Path(__file__).resolve().parents[1]


@dataclass
class Design:
    label: str
    model: NormalForm
    nx_base: int


class Experiment:
    """Load the shared scenario and four discrete designs once per experiment."""

    def __init__(self):
        reader = CODE / "common" / "experiment_config.rb"
        self.settings = json.loads(subprocess.check_output(["ruby", "-W0", reader, "--mpc"]))
        data = loadmat(CODE / "problem06" / "mpc_models.mat", simplify_cells=True)
        if data["stamp"] != self.settings["model_stamp"]:
            raise ValueError("Model settings changed. Run exportMpcModels in MATLAB.")
        self.op = data["op"]
        self.t = data["t"]
        self.Ts = self.settings["problem_2"]["Ts"]
        self.reference = data["reference"]
        p = self.settings["fourtank_constants"]
        self.pump_limits = np.column_stack((p["u_min"], p["u_max"]))
        disturbance = self.settings["problem_6"]
        times = np.asarray(disturbance["bias_times"])
        steps = np.asarray(disturbance["bias_steps"])
        self.bias = steps[:, None] * (self.t >= times[:, None])
        self.designs = []
        for key, label in (("analytical", "P5 analytic"), ("identified", "P4 identified")):
            base = data[key]["ordinary"]
            nx = len(base["A"])
            for variant in ("ordinary", "augmented"):
                m = data[key][variant]
                x_s = np.zeros(len(m["A"]))
                if key == "analytical":
                    x_s[:nx] = self.op["x"]
                model = NormalForm(A=m["A"], B=m["B"], Cy=m["C"], Cz=m["C"],
                                   G=m["G"], Rww=m["Q"], Rvv=m["R"], x_s=x_s,
                                   u_s=self.op["u"], y_s=self.op["z"], z_s=self.op["z"])
                name = label if variant == "ordinary" else label + " + offset-free"
                self.designs.append(Design(name, model, nx))

    def regulator(self, chapter):
        """Each chapter retains the preceding cost and adds one set of constraints."""
        weights = self.settings["problem_8"]
        spec = RegulatorSpec(weights["N"], np.diag(weights["Wz"]),
                             np.diag(weights["Wu"]), np.diag(weights["Wdu"]))
        if chapter >= 9:
            bounds = self.settings["problem_9"]
            spec.input_constraints = InputConstraints(u_min=np.array(bounds["u_min"]),
                                                      u_max=np.array(bounds["u_max"]))
        if chapter == 10:
            band = self.settings["problem_10"]
            l2, l1 = np.diag(band["slack_l2"]), np.diag(band["slack_l1"])
            spec.soft_output_constraints = SoftOutputConstraint(
                np.array(band["z_soft_min"]), np.array(band["z_soft_max"]), l2, l1, l2, l1)
        return spec

    def reference_steps(self):
        """Indices of physical setpoint changes on the sensor grid."""
        return 1 + np.flatnonzero(np.any(np.diff(self.reference, axis=1) != 0, axis=0))


def prediction_figure(chapter, name):
    exp = Experiment()
    spec = exp.regulator(chapter)
    first_step = exp.reference_steps()[0]
    start = first_step - exp.settings["problem_8"]["preview_step_sample"]
    window = exp.reference[:, start:start + spec.N + 1]
    if start < 0 or window.shape[1] != spec.N + 1:
        raise ValueError("Prediction window must fit within the configured experiment")
    t = np.arange(spec.N + 1) * exp.Ts
    states, inputs, slacks = {}, {}, {}
    # Illustrative initial estimate: the first Problem 6 bias change is known.
    first_change = min(exp.settings["problem_6"]["bias_times"])
    bias = exp.bias[:, np.searchsorted(exp.t, first_change)]
    for design in exp.designs:
        m = design.model
        x0 = m.x_s.copy()
        if m.nx > design.nx_base:
            x0[design.nx_base:] = bias
        mpc = MPCController(m, spec, x0=x0, u_prev=m.u_s)
        mpc.regulate(window[:, 1:].T.ravel())
        sol = mpc.last_solution
        states[design.label] = np.column_stack((m.Cz @ (x0 - m.x_s), sol.Z.reshape(-1, m.nz).T))
        inputs[design.label] = sol.U.reshape(-1, m.nu).T
        if spec.soft_output_constraints:
            for key in ("S", "T"):
                slacks.setdefault(key, []).append(sol.blocks[key].reshape(-1, m.nz).T)

    results = CODE / f"problem{chapter:02d}" / "results"
    results.mkdir(exist_ok=True)
    setpoint = window - exp.op["z"][:, None]
    bounds, band = spec.input_constraints, spec.soft_output_constraints
    fig = plot_predictions(t, states, inputs, setpoint,
                           input_bounds=np.column_stack((bounds.u_min, bounds.u_max)) if bounds else None,
                           output_band=np.column_stack((band.r_min, band.r_max)) if band else None,
                           z_labels=["Δh₁ [cm]", "Δh₂ [cm]"], u_labels=["ΔF₁ [cm³/s]", "ΔF₂ [cm³/s]"],
                           title=f"Problem {chapter} — {name.replace('_', ' ')}", save=results / name)
    import matplotlib.pyplot as plt
    plt.close(fig)
    np.savez(results / f"{name}.npz", t=t, setpoint=setpoint, labels=list(states),
             Z=np.stack(list(states.values())), U=np.stack(list(inputs.values())),
             initial_bias=bias, **slacks)
    for suffix in ("pdf", "png"):
        publish(chapter, results/f"{name}.{suffix}")
    print(results / f"{name}.npz")
