"""Problem 11 - Closed-loop simulations of the MPCs on linear and nonlinear plants.

Whereas Problems 8-10 ran a single open-loop predictive pass, here each design
system from common.four_tank_models.design_systems() (P5 analytic / P4
identified x standard / offset-free) closes the loop with a plant for T = 180
samples (Ts = 5 s, 900 s; the slowest open-loop time constant is ~90 s). Each
sample runs the full feedback cycle (common/closed_loop.py, Lecture 7 Slide
34): physical measurement -> deviation -> static Kalman update -> MPC QP ->
physical input -> applied to the plant (clipped to the physical pump range).

Plants (Problem 11 asks for both model classes):
- "linear":    the P5 analytic model with the Problem 6 noise levels and a
               constant F3/F4 inflow bias W_TRUE (LinearPlant bias);
- "nonlinear": the ported four-tank SDE model (NonlinearFourTankPlant, same
               noise levels and bias). Identified-model controllers therefore
               also face plant-model mismatch.

Scenario shared with Problems 8-10: reference steps h0 -> h0 + [4; 2] cm at
k = K_STEP (t = 25 s); the true disturbance bias W_TRUE = [15; 0] cm^3/s is
active from t = 0, so the standard systems keep a steady-state offset that the
offset-free systems remove. Regulator: the Problem 10 spec (input box
[U_MIN, U_MAX] = [0, 25] cm^3/s deviation, N = 20, Wz = 10*I, Wu = 0.01*I,
Wdu = I), with the soft output constraint as a +-2 cm DEAD ZONE AROUND THE
REFERENCE (SoftOutputConstraint.deadzone) instead of Problem 10's absolute
[1, 3] cm band: an absolute band below the +4 cm h1 step would make the
reference unreachable by design and the settle-time metrics trivially NaN.

Statistics per run (common/closed_loop.compute_metrics): per-output time to
first hit and to settle inside the +-TOL_REL*|step| band around the post-step
reference, overshoot beyond the reference [cm and % of step], total L2
tracking error over the whole run, and the steady-state offset over the last
10 %. Monte Carlo over N_SEEDS noise realizations is spread across all cores
(common/closed_loop.run_monte_carlo, ProcessPoolExecutor); seeds are spawned
from BASE_SEED so the whole campaign is reproducible, and the same seed index
reuses the same noise realization across systems (paired comparison).

Run from code/:  .venv/bin/python problem11/problemformulation.py
Writes results/closed_loop_{linear,nonlinear}.{png,pdf} (median-L2
trajectories), results/closed_loop_metrics.{png,pdf} (bar charts), and
results/closed_loop_mpc.npz (all per-run metrics + representative runs).
"""
import dataclasses
import os
import sys
import time
import warnings
from pathlib import Path

# Worker processes do only tiny-matrix algebra: keep BLAS single-threaded to
# avoid 16-process x N-thread oversubscription in the Monte Carlo pool.
for _bls in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_bls, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.MPC import (InputConstraints, LinearPlant, MPCController,
                        RegulatorSpec, SoftOutputConstraint)
from common.closed_loop import (ClosedLoopResult, compute_metrics,
                                run_closed_loop, run_monte_carlo)
from common.four_tank_models import (SIGMA_F, SIGMA_Y, U0,
                                     NonlinearFourTankPlant, design_systems,
                                     steady_state)
from common.plotting import plot_predictions

TS = 5.0
T = 180                           # samples (900 s; slowest time constant ~90 s)
K_STEP = 5                        # reference step at t = 25 s
R_STEP = np.array([4.0, 2.0])     # level reference step [cm]
W_TRUE = np.array([15.0, 0.0])    # true F3/F4 inflow bias from t = 0 [cm^3/s]
U_MIN = 0.0 * np.ones(2)          # pump-flow deviation bounds (Problem 9) [cm^3/s]
U_MAX = 25.0 * np.ones(2)
DEAD_ZONE = 2.0 * np.ones(2)      # soft output dead zone around the reference [cm]
W_SLACK_L2 = 10.0 * np.eye(2)     # slack penalties (Problem 10)
W_SLACK_L1 = 1.0 * np.eye(2)
PUMP_LIMITS = np.array([[0.0, 1000.0], [0.0, 1000.0]])   # physical pump range [cm^3/s]
N_SEEDS = 32                      # Monte Carlo runs per system x plant
BASE_SEED = 11_2026
TOL_REL = 0.10                    # hit/settle band half-width, fraction of the step

spec = RegulatorSpec(
    N=20, Wz=10.0 * np.eye(2), Wu=0.01 * np.eye(2), Wdu=np.eye(2),
    input_constraints=InputConstraints(u_min=U_MIN, u_max=U_MAX),
    soft_output_constraints=SoftOutputConstraint.deadzone(
        DEAD_ZONE, W_SLACK_L2, W_SLACK_L1),
)

PLANT_KINDS = ("linear", "nonlinear")


def reference_trajectory():
    """(2, T+1) physical reference: h0, stepping to h0 + R_STEP at k = K_STEP."""
    z_s = steady_state().h[:2]
    r = np.tile(z_s, (T + 1, 1)).T
    r[:, K_STEP:] += R_STEP[:, None]
    return r


def make_configs(n_seeds, base_seed, systems=None, plants=None,
                 keep_trajectory=False, sigma_F=SIGMA_F, sigma_y=SIGMA_Y):
    """Picklable per-run configs; the same seed index is reused across systems
    and plant kinds (paired noise realizations)."""
    systems = systems or [s.label for s in design_systems(TS)]
    plants = plants or list(PLANT_KINDS)
    spawned = np.random.SeedSequence(base_seed).spawn(n_seeds)
    seeds = [int(s.generate_state(1)[0]) for s in spawned]
    return [{
        "system": system, "plant": plant, "seed": seeds[i],
        "bias": W_TRUE, "sigma_F": sigma_F, "sigma_y": sigma_y,
        "keep_trajectory": keep_trajectory,
    } for system in systems for plant in plants for i in range(n_seeds)]


def run_experiment(config):
    """One closed-loop run; rebuilds system, plant, and controller from the
    config so it can run in any worker process. Returns the metrics dict, plus
    the ClosedLoopResult when config["keep_trajectory"]."""
    system = next(s for s in design_systems(TS) if s.label == config["system"])
    nf = system.model
    if config["plant"] == "linear":
        plant_nf = next(s for s in design_systems(TS)
                        if s.label == "P5 analytic").model
        plant_nf = dataclasses.replace(
            plant_nf, Rww=config["sigma_F"]**2 * np.eye(2),
            Rvv=config["sigma_y"]**2 * np.eye(2))
        plant = LinearPlant(plant_nf, x0=plant_nf.x_s,
                            seed=config["seed"], bias=config["bias"])
    elif config["plant"] == "nonlinear":
        plant = NonlinearFourTankPlant(bias=config["bias"], Ts=TS,
                                       sigma_F=config["sigma_F"],
                                       sigma_y=config["sigma_y"],
                                       seed=config["seed"])
    else:
        raise ValueError(f"unknown plant kind {config['plant']!r}")

    mpc = MPCController(nf, spec, x0=nf.x_s, u_prev=nf.u_s)
    result = run_closed_loop(mpc, plant, reference_trajectory(), TS,
                             u_limits=PUMP_LIMITS,
                             meta={"system": config["system"],
                                   "plant": config["plant"],
                                   "seed": config["seed"]})
    metrics = compute_metrics(result, K_STEP, TOL_REL)
    if config.get("keep_trajectory"):
        return metrics, result
    return metrics


def check():
    """Cross-checks for the closed-loop campaign (run on every execution)."""
    # (iv) metrics on a synthetic trajectory with a known answer: step of 2 at
    # k = 5, first band entry at k = 12, overshoot excursion at k = 13..19,
    # settled from k = 20 on.
    t_syn = np.arange(31) * TS
    r_syn = np.where(np.arange(31) >= 5, 2.0, 0.0)[None, :]
    z_syn = np.zeros(31)
    z_syn[12] = 1.95
    z_syn[13:20] = 2.3
    z_syn[20:] = 2.0
    syn = ClosedLoopResult(t=t_syn, z=z_syn[None, :], y=z_syn[None, :],
                           u=np.zeros((1, 30)), r=r_syn,
                           x_hat=np.zeros((1, 31)), meta={})
    m = compute_metrics(syn, step_index=5, tol_rel=0.05)
    assert np.isclose(m["t_hit"][0], (12 - 5) * TS), "t_hit wrong"
    assert np.isclose(m["t_settle"][0], (20 - 5) * TS), "t_settle wrong"
    assert np.isclose(m["overshoot"][0], 0.3), "overshoot wrong"
    assert np.isclose(m["overshoot_rel"][0], 15.0), "overshoot_rel wrong"
    assert np.isclose(m["l2"], np.sqrt(TS * (7 * 2.0**2 + 0.05**2 + 7 * 0.3**2))), \
        "L2 error wrong"
    assert np.isclose(m["ss_offset"][0], 0.0), "ss_offset wrong"

    # (i) determinism: the same config reproduces the run exactly.
    cfg = make_configs(1, BASE_SEED, systems=["P4 identified + offset-free"],
                       keep_trajectory=True)[0]
    m1, res1 = run_experiment(cfg)
    m2, res2 = run_experiment(cfg)
    assert np.array_equal(res1.z, res2.z) and np.array_equal(res1.u, res2.u), \
        "same seed does not reproduce the trajectory"
    for key in m1:
        assert np.allclose(np.atleast_1d(m1[key]), np.atleast_1d(m2[key]),
                           equal_nan=True), f"metric {key} not reproducible"

    # (ii) serial and parallel Monte Carlo agree metric-for-metric.
    cfgs = make_configs(2, BASE_SEED + 1,
                        systems=["P5 analytic", "P5 analytic + offset-free"])
    serial = run_monte_carlo(run_experiment, cfgs, workers=1)
    parallel = run_monte_carlo(run_experiment, cfgs, workers=2)
    for a, b in zip(serial, parallel):
        for key in a:
            assert np.allclose(np.atleast_1d(a[key]), np.atleast_1d(b[key]),
                               equal_nan=True), \
                f"parallel result differs from serial for metric {key}"

    # (iii) zero-noise linear plant: the offset-free controller removes the
    # F3-bias steady-state offset, the standard controller keeps a visible one.
    for label, offset_free in (("P5 analytic + offset-free", True),
                               ("P5 analytic", False)):
        cfg = make_configs(1, BASE_SEED + 2, systems=[label], plants=["linear"],
                           sigma_F=0.0, sigma_y=0.0)[0]
        off = np.abs(run_experiment(cfg)["ss_offset"])
        if offset_free:
            assert np.all(off < 0.1), \
                f"{label} should track without offset, got {off} cm"
        else:
            assert np.any(off > 0.5), \
                f"{label} should keep a visible offset, got {off} cm"
    print("checks passed: metrics definitions, determinism, "
          "serial == parallel, offset-free vs standard steady state")


def aggregate(configs, results):
    """Group (configs, metrics) by (system, plant), preserving config order."""
    grouped = {}
    for cfg, m in zip(configs, results):
        key = (cfg["system"], cfg["plant"])
        grouped.setdefault(key, ([], []))
        grouped[key][0].append(cfg)
        grouped[key][1].append(m)
    return grouped


def _nanstat(vals, fn):
    """NaN-aware statistic without the all-NaN RuntimeWarning (never-settled runs)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(vals)


def _worst(metrics, key):
    """Per-run worst channel of a per-output metric (NaN-aware for t_settle)."""
    vals = np.array([np.asarray(m[key], dtype=float) for m in metrics])
    return _nanstat(vals, lambda v: np.nanmax(v, axis=1))


def report(grouped, systems):
    """Print the mean +/- std statistics table per system and plant."""
    for plant in PLANT_KINDS:
        print(f"\n  {plant} plant (mean +/- std over seeds; "
              "ns = never-settled runs):")
        print(f"    {'system':30s} {'t_hit h1/h2 [s]':>22s} "
              f"{'t_settle h1/h2 [s]':>22s} {'overshoot h1/h2 [%]':>20s} "
              f"{'L2 [cm*sqrt(s)]':>18s} {'offset h1/h2 [cm]':>20s}")
        for system in systems:
            _, ms = grouped[(system.label, plant)]

            def stat(key, i, digits=1):
                v = np.array([m[key][i] for m in ms], dtype=float)
                n_nan = int(np.isnan(v).sum())
                s = (f"{_nanstat(v, np.nanmean):6.{digits}f}"
                     f"+/-{_nanstat(v, np.nanstd):5.{digits}f}")
                return s + (f"({n_nan}ns)" if n_nan else "")

            l2 = np.array([m["l2"] for m in ms])
            print(f"    {system.label:30s} "
                  f"{stat('t_hit', 0, 0):>10s}/{stat('t_hit', 1, 0):>10s}  "
                  f"{stat('t_settle', 0, 0):>10s}/{stat('t_settle', 1, 0):>10s}  "
                  f"{stat('overshoot_rel', 0):>9s}/{stat('overshoot_rel', 1):>9s}  "
                  f"{np.mean(l2):8.1f}+/-{np.std(l2):6.1f}    "
                  f"{stat('ss_offset', 0, 2):>9s}/{stat('ss_offset', 1, 2):>9s}")


def representative_runs(grouped):
    """Re-run the median-L2 seed per system x plant, keeping trajectories."""
    reps = {}
    for key, (cfgs, ms) in grouped.items():
        l2 = np.array([m["l2"] for m in ms])
        median = cfgs[int(np.argsort(l2)[len(l2) // 2])]
        _, res = run_experiment({**median, "keep_trajectory": True})
        reps[key] = res
    return reps


def plot_metric_bars(grouped, systems, save):
    """Grouped bar chart (mean +/- std over seeds) of the headline metrics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("t_settle", "worst-channel settling time [s]\n(never-settled censored at the 900 s horizon)"),
              ("overshoot_rel", "worst-channel overshoot [%]"),
              ("l2", "L2 tracking error [cm $\\sqrt{s}$]")]
    x = np.arange(len(systems))
    width = 0.35
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, (key, ylabel) in zip(axes, panels):
        for j, plant in enumerate(PLANT_KINDS):
            means, stds = [], []
            for system in systems:
                _, ms = grouped[(system.label, plant)]
                if key == "l2":
                    vals = np.array([m["l2"] for m in ms])
                elif key == "t_settle":
                    censored = [np.where(np.isnan(m[key]), T * TS, m[key])
                                for m in ms]
                    vals = np.max(censored, axis=1)
                else:
                    vals = _worst(ms, key)
                means.append(_nanstat(vals, np.nanmean))
                stds.append(_nanstat(vals, np.nanstd))
            ax.bar(x + (j - 0.5) * width, means, width, yerr=stds,
                   capsize=3, label=plant)
        ax.set_xticks(x)
        ax.set_xticklabels([s.label.replace(" + ", "\n+ ") for s in systems],
                           fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize="small")
    fig.suptitle("Problem 11 - closed-loop Monte Carlo statistics "
                 f"({len(next(iter(grouped.values()))[1])} seeds per bar)")
    fig.tight_layout()
    fig.savefig(f"{save}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{save}.pdf", bbox_inches="tight")
    return fig


def stack_metric(grouped, systems, key):
    """(n_systems, n_plants, n_seeds[, nz]) array of one metric."""
    return np.stack([
        np.stack([np.stack([np.asarray(m[key]) for m in grouped[(s.label, p)][1]])
                  for p in PLANT_KINDS])
        for s in systems])


def main(workers=None, n_seeds=N_SEEDS):
    check()
    systems = design_systems(TS)
    configs = make_configs(n_seeds, BASE_SEED)

    t0 = time.perf_counter()
    results = run_monte_carlo(run_experiment, configs, workers)
    wall = time.perf_counter() - t0
    n_workers = workers or (os.cpu_count() or 1)
    print(f"\n{len(configs)} closed-loop experiments in {wall:.1f} s "
          f"({n_workers} workers, {1e3 * wall / len(configs):.0f} ms avg)")

    grouped = aggregate(configs, results)
    report(grouped, systems)
    reps = representative_runs(grouped)

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    r = reference_trajectory()
    t = np.arange(T + 1) * TS
    savez = {
        "t": t, "reference": r,
        "systems": np.array([s.label for s in systems]),
        "plants": np.array(PLANT_KINDS),
    }
    for key in ("t_hit", "t_settle", "overshoot", "overshoot_rel",
                "l2", "l2_per_output", "ss_offset"):
        savez[key] = stack_metric(grouped, systems, key)
    for plant in PLANT_KINDS:
        states = {s.label: reps[(s.label, plant)].z for s in systems}
        inputs = {s.label: reps[(s.label, plant)].u for s in systems}
        savez[f"Z_{plant}"] = np.stack(list(states.values()))
        savez[f"U_{plant}"] = np.stack(list(inputs.values()))
        plot_predictions(
            t, states, inputs, r,
            input_bounds=np.column_stack([U0 + U_MIN, U0 + U_MAX]),
            z_labels=[f"$h_{i + 1}$ [cm]" for i in range(2)],
            u_labels=[f"$F_{j + 1}$ [cm$^3$/s]" for j in range(2)],
            title=f"Problem 11 - closed loop on the {plant} plant "
                  "(median-L2 seed per system)",
            save=results_dir / f"closed_loop_{plant}",
        )
    plot_metric_bars(grouped, systems, results_dir / "closed_loop_metrics")
    np.savez(results_dir / "closed_loop_mpc.npz", **savez)
    print(f"\nartifacts written to {results_dir}")


if __name__ == "__main__":
    main()
