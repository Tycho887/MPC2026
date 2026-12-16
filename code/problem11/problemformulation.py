"""Problem 11. Compare three Python MPCs on the linear and nonlinear MATLAB SDEs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.closed_loop import compute_metrics, run_closed_loops
from common.MPC import MPCController
from common.mpc_experiment import Experiment
from common.plotting import plot_predictions

RESULTS = Path(__file__).parent / "results"
PLANTS = {"linear_sde": "linear_sde", "nonlinear_sde": "sde"}


def controller_cases(exp):
    settings = exp.settings["problem_11"]
    return [(key, run) for key, run in settings.items() if key.startswith("exp_")]


def simulate(engine, exp, plant_kind, seed, cases, *, preview=False, record=False,
             reference=None, bias=None):
    """Run each controller/design on its own paired plant trajectory.

    Reference and mean-inflow overrides support the sinusoidal experiment; the
    defaults retain the step-tracking scenario.
    """
    from common.matlab2python import MatlabPlant

    controllers, metadata = [], []
    for key, run, design in cases:
        controllers.append(MPCController(design.model, exp.regulator(run["controller"])))
        metadata.append(dict(experiment=key, controller=run["label"], system=design.label,
                             plant=plant_kind, seed=seed, preview=preview, nx_base=design.nx_base))
    reference = exp.reference if reference is None else reference
    bias = exp.bias if bias is None else bias
    plant = MatlabPlant(engine, PLANTS[plant_kind], seed=seed, bias=bias)
    return run_closed_loops(controllers, plant, reference, exp.Ts, exp.pump_limits,
                            metadata, preview=preview, record=record)


def score(result, steps, tolerance):
    """Summarize each reference plateau and the tracking error over the full record."""
    rows = []
    for k, stop in zip(steps, [*steps[1:], len(result.t)]):
        m = compute_metrics(result, k, tol_rel=tolerance, stop_index=stop)
        for j in range(result.z.shape[0]):
            row = {key: result.meta[key] for key in ("experiment", "controller", "system", "plant", "seed")}
            rows.append(dict(row, step_s=result.t[k], tank=j+1, hit_s=m["t_hit"][j],
                             settle_s=m["t_settle"][j], overshoot_cm=m["overshoot"][j],
                             overshoot_percent=m["overshoot_rel"][j], run_l2=m["l2"],
                             channel_l2=m["l2_per_output"][j], final_offset_cm=m["ss_offset"][j]))
    return rows


def plot_comparison(exp, runs, plant_kind):
    """Compare controllers at the same plant, design, and noise realization."""
    for design in exp.designs:
        selected = [r for r in runs if r.meta["system"] == design.label]
        states = {r.meta["controller"]: r.z for r in selected}
        inputs = {r.meta["controller"]: r.u for r in selected}
        slug = design.label.lower().replace(" + ", "_").replace(" ", "_")
        fig = plot_predictions(exp.t, states, inputs, exp.reference,
                               z_labels=["h₁ [cm]", "h₂ [cm]"], u_labels=["F₁ [cm³/s]", "F₂ [cm³/s]"],
                               title=f"{design.label}, {plant_kind.replace('_', ' ')}, seed {runs[0].meta['seed']}",
                               save=RESULTS / f"closed_loop_{plant_kind}_{slug}")
        import matplotlib.pyplot as plt
        plt.close(fig)


def plot_tracking_errors(exp, l2):
    """Mean and standard deviation of whole-run tracking error across paired seeds."""
    import matplotlib.pyplot as plt

    designs = [d.label for d in exp.designs]
    plants = exp.settings["problem_11"]["plants"]
    fig, axes = plt.subplots(1, len(plants), sharey=True, squeeze=False,
                             figsize=(5 * len(plants), 3.5), layout="constrained")
    for plant, ax in zip(plants, axes[0]):
        for i, (key, run) in enumerate(controller_cases(exp)):
            samples = np.array([l2[plant, key, design] for design in designs])
            ax.errorbar(np.arange(len(designs)) + 0.12*(i-1), samples.mean(axis=1),
                        yerr=samples.std(axis=1), fmt="o", capsize=3, label=run["label"])
        ax.set_xticks(np.arange(len(designs)), [d.replace(" + ", "\n") for d in designs])
        ax.set_title(plant.replace("_", " "))
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].set_ylabel("Tracking error L₂ [cm √s]")
    axes[0, 0].legend(fontsize="small")
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"closed_loop_metrics.{ext}", dpi=200)
    plt.close(fig)


def main(n_seeds=None):
    import matlab.engine

    exp = Experiment()
    cfg = exp.settings["problem_11"]
    count = cfg["n_seeds"] if n_seeds is None else n_seeds
    if count < 1:
        raise ValueError("The campaign requires at least one seed")
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(cfg["base_seed"]).spawn(count)]
    cases = [(key, run, design) for key, run in controller_cases(exp) for design in exp.designs]
    RESULTS.mkdir(exist_ok=True)
    rows, representative = [], {}
    l2 = defaultdict(list)
    with matlab.engine.start_matlab() as engine:
        for i, seed in enumerate(seeds):
            for plant_kind in cfg["plants"]:
                runs = simulate(engine, exp, plant_kind, seed, cases)
                for result in runs:
                    metrics = score(result, exp.reference_steps(), cfg["tolerance"])
                    rows.extend(metrics)
                    l2[plant_kind, result.meta["experiment"], result.meta["system"]].append(metrics[0]["run_l2"])
                if i == 0:
                    plot_comparison(exp, runs, plant_kind)
                    representative["Z_" + plant_kind] = np.stack([r.z for r in runs])
                    representative["U_" + plant_kind] = np.stack([r.u for r in runs])
            print(f"Completed paired seed {i+1}/{count}", flush=True)
    plot_tracking_errors(exp, l2)
    with (RESULTS / "closed_loop_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(RESULTS / "closed_loop_mpc.npz", t=exp.t, reference=exp.reference,
                        bias=exp.bias, plants=cfg["plants"], seeds=seeds, representative_seed=seeds[0],
                        experiments=[key for key, _, _ in cases], systems=[d.label for _, _, d in cases],
                        controllers=[run["label"] for _, run, _ in cases], **representative)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, help="number of paired seeds (default from YAML)")
    main(parser.parse_args().seeds)
