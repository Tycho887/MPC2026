"""Problem 11 sinusoidal tracking on paired linear and nonlinear MATLAB plants."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.mpc_experiment import Experiment
from common.report_export import publish
from problem11.problemformulation import RESULTS, controller_cases, simulate


def reference_deviation(exp):
    """Successive equal-amplitude sine cycles for both lower-tank levels."""
    cfg = exp.settings["problem_11"]
    period = float(cfg["oscillation_period"])
    amplitudes = np.asarray(cfg["oscillation_amplitudes"], dtype=float)
    if period <= 0 or amplitudes.size == 0:
        raise ValueError("Sinusoidal period and at least one amplitude are required")
    cycle = np.minimum((exp.t // period).astype(int), len(amplitudes)-1)
    deviation = amplitudes[cycle] * np.sin(2*np.pi*exp.t/period)
    return np.broadcast_to(deviation, (2, len(exp.t)))


def paired_seed(exp):
    return int(np.random.SeedSequence(exp.settings["problem_11"]["base_seed"])
               .spawn(1)[0].generate_state(1)[0])


def record(exp, engine):
    """Store deviations as (controller, tank, sample), matching the report archive."""
    design = next(d for d in exp.designs if d.label == "P5 analytic + offset-free")
    cases = [(key, run, design) for key, run in controller_cases(exp)]
    deviation = reference_deviation(exp)
    reference = exp.op["z"][:, None] + deviation
    bias = np.zeros_like(exp.bias)
    data = dict(t=exp.t, reference=deviation)
    for plant_kind in exp.settings["problem_11"]["plants"]:
        runs = simulate(engine, exp, plant_kind, paired_seed(exp), cases,
                        reference=reference, bias=bias)
        data[plant_kind] = np.stack([run.z-exp.op["z"][:, None] for run in runs])
    return data


def render(out, exp):
    """Render tank 1 and the largest linear/nonlinear difference across both tanks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(out/"oscillations.npz") as archive:
        data = dict(archive)
    labels = [run["label"] for _, run in controller_cases(exp)]
    t, reference = data["t"], data["reference"]
    linear, nonlinear = data["linear_sde"], data["nonlinear_sde"]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout="constrained")
    axes[0].plot(t, reference[0], "k--", linewidth=1.2, label="Reference")
    for i, label in enumerate(labels):
        axes[0].plot(t, nonlinear[i, 0], label=label)
    axes[0].set_ylabel("Tank 1 deviation [cm]")
    axes[0].legend(fontsize="small")
    difference = np.max(np.abs(linear-nonlinear), axis=1)
    for i, label in enumerate(labels):
        axes[1].plot(t, difference[i], label=label)
    axes[1].set_ylabel("Maximum plant difference [cm]")
    axes[1].set_xlabel("Time [s]")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.axvline(0, color="none")
    fig.savefig(out/"oscillations.pdf", bbox_inches="tight")
    fig.savefig(out/"oscillations.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true", help="render the saved record without MATLAB")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    exp = Experiment()
    if not args.render_only:
        import matlab.engine
        with matlab.engine.start_matlab() as engine:
            data = record(exp, engine)
        np.savez_compressed(args.out/"oscillations.npz", **data)
    render(args.out, exp)
    if args.out.resolve() == RESULTS.resolve():
        for suffix in ("pdf", "png"):
            publish(11, args.out/f"oscillations.{suffix}")
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
