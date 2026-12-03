"""Problem 11 - Movies: Kalman filter state, uncertainty, predictions vs reference.

Simulates the closed loop (same feedback cycle and regulator spec as
problemformulation.py) against a staircase reference with up/down steps of
varied amplitude, records the per-sample filter and regulator detail
(common/closed_loop.run_closed_loop with record=True, preview=True), and saves
it to CSV. A separate loader turns the CSVs into an mp4 animation, so
re-rendering never re-simulates:

    simulate(...)            -> recorded ClosedLoopResult
    write_csvs(prefix, ...)  -> *_series.csv, *_horizon.csv, *_meta.csv
    animate(prefix, ...)     -> <prefix>.mp4  (or .gif without ffmpeg)
    snapshot(prefix, k, ...) -> single frame as PNG (report figures)

With preview=True the MPC optimizes against the future reference window over
its N = 20 horizon (reference feedforward), so the animations show the
predictions bending toward an upcoming step ~100 s before it happens. The
recorded uncertainty comes from the stationary filter: the filtered-state
covariance (estimate bands), the innovation covariance, and the open-loop
covariance propagation over the horizon (the prediction tube), all constant
for the static Kalman filter.

Animated systems: the four design systems (analytic/identified x
standard/offset-free) on the nonlinear plant with one shared seed (paired
noise). The offset-free disturbance panels show the F3/F4 bias states
converging to the true +15 cm^3/s inflow bias; the standard systems have no
bias states, which is exactly why they keep a steady-state offset.

Run from code/:  .venv/bin/python problem11/animation.py
Artifacts in results/: anim_<plant>_<system>_{series,horizon,meta}.csv,
anim_<plant>_<system>.mp4, and snapshot PNGs of the offset-free run.
"""
import csv
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.MPC import LinearPlant, MPCController
from common.closed_loop import run_closed_loop
from common.four_tank_models import (D0, SIGMA_F, SIGMA_Y, U0,
                                     NonlinearFourTankPlant, design_systems,
                                     steady_state)
from problem11.problemformulation import (BASE_SEED, PUMP_LIMITS, TS, W_TRUE,
                                          spec)

T_ANIM = 240                        # samples (1200 s at Ts = 5 s)
STEP_SAMPLES = (40, 80, 120, 160, 200)
# Absolute deviations from the operating levels after each step time; the
# jumps are (+4,+2), (-2,-3), (+6,+5), (-10,-6), (+2,+2): up and down, mixed
# amplitudes, levels stay within [26, 46] cm.
STEP_DEVIATIONS = ((4.0, 2.0), (2.0, -1.0), (8.0, 4.0), (-2.0, -2.0), (0.0, 0.0))
ANIM_SEED = BASE_SEED + 100
FPS = 25
RESULTS_DIR = Path(__file__).parent / "results"


def staircase_reference():
    """(2, T_ANIM+1) physical reference: piecewise-constant staircase."""
    z_s = steady_state().h[:2]
    r = np.tile(z_s, (T_ANIM + 1, 1)).T
    for k0, dev in zip(STEP_SAMPLES, STEP_DEVIATIONS):
        r[:, k0:] = (z_s + np.asarray(dev))[:, None]
    return r


def simulate(system_label, plant_kind="nonlinear", seed=ANIM_SEED,
             preview=True, reference=None, sigma_F=SIGMA_F, sigma_y=SIGMA_Y):
    """One recorded closed-loop run against the staircase reference.

    Rebuilds system, plant, and controller from the labels (same builders and
    regulator spec as problemformulation.py) and runs run_closed_loop with
    record=True, so the result carries the filter internals, the planned and
    predicted horizons, and the stationary uncertainty measures. Derived
    signals used by the CSV export (level estimate, F3/F4 inflow estimate)
    are stashed in result.meta.
    """
    system = next(s for s in design_systems(TS) if s.label == system_label)
    nf = system.model
    if plant_kind == "linear":
        plant_nf = next(s for s in design_systems(TS)
                        if s.label == "P5 analytic").model
        plant_nf = dataclasses.replace(
            plant_nf, Rww=sigma_F**2 * np.eye(2), Rvv=sigma_y**2 * np.eye(2))
        plant = LinearPlant(plant_nf, x0=plant_nf.x_s, seed=seed, bias=W_TRUE)
    elif plant_kind == "nonlinear":
        plant = NonlinearFourTankPlant(bias=W_TRUE, Ts=TS, sigma_F=sigma_F,
                                       sigma_y=sigma_y, seed=seed)
    else:
        raise ValueError(f"unknown plant kind {plant_kind!r}")

    mpc = MPCController(nf, spec, x0=nf.x_s, u_prev=nf.u_s)
    ref = staircase_reference() if reference is None else reference
    result = run_closed_loop(
        mpc, plant, ref, TS, u_limits=PUMP_LIMITS, preview=preview, record=True,
        meta={"system": system_label, "plant": plant_kind, "seed": seed,
              "preview": preview, "nx_base": system.nx_base,
              "sigma_F": sigma_F, "sigma_y": sigma_y})

    # Level estimate and F3/F4 inflow estimate (offset-free bias states only).
    result.meta["z_est"] = nf.Cz @ result.x_hat + nf.z_s[:, None]
    if system.nx_base < nf.nx:
        result.meta["d_hat"] = D0[:, None] + result.x_hat[system.nx_base:]
        result.meta["sig_d"] = result.sig_x[system.nx_base:]
    else:
        result.meta["d_hat"] = np.full((2, result.t.size), np.nan)
        result.meta["sig_d"] = np.full(2, np.nan)
    return result


# ---------------------------------------------------------------------------
# CSV export / import
# ---------------------------------------------------------------------------

def write_csvs(prefix, result):
    """Write <prefix>_{series,horizon,meta}.csv; return the three paths."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    t, T = result.t, result.u.shape[1]
    N = result.z_pred.shape[1]
    meta = result.meta

    def padded(row):
        return np.concatenate([row, [np.nan]])

    series = {
        "k": np.arange(T + 1), "t": t,
        "r1": result.r[0], "r2": result.r[1],
        "z1": result.z[0], "z2": result.z[1],
        "y1": result.y[0], "y2": result.y[1],
        "u1": padded(result.u[0]), "u2": padded(result.u[1]),
        "yp1": padded(result.y_pred[0]), "yp2": padded(result.y_pred[1]),
        "e1": padded(result.innovation[0]), "e2": padded(result.innovation[1]),
        "h1_hat": meta["z_est"][0], "h2_hat": meta["z_est"][1],
        "d3_hat": meta["d_hat"][0], "d4_hat": meta["d_hat"][1],
    }
    # Constant 1-sigma columns (stationary filter): estimate, innovation, bias.
    for name, val in (("sz1", result.sig_y[0]), ("sz2", result.sig_y[1]),
                      ("se1", result.sig_innov[0]), ("se2", result.sig_innov[1]),
                      ("sd3", meta["sig_d"][0]), ("sd4", meta["sig_d"][1])):
        series[name] = np.full(T + 1, val)
    names = list(series)
    np.savetxt(prefix.with_name(prefix.name + "_series.csv"),
               np.column_stack([series[n] for n in names]),
               delimiter=",", header=",".join(names), comments="")

    ks = np.repeat(np.arange(T), N)
    js = np.tile(np.arange(N), T)
    horizon = np.column_stack([
        ks, t[ks], js, (js + 1) * result.Ts,
        result.z_pred[0].T.reshape(-1), result.z_pred[1].T.reshape(-1),
        result.u_pred[0].T.reshape(-1), result.u_pred[1].T.reshape(-1),
        np.tile(result.tube[0], T), np.tile(result.tube[1], T),
    ])
    np.savetxt(prefix.with_name(prefix.name + "_horizon.csv"), horizon,
               delimiter=",",
               header="k,t,j,t_ahead,h1_pred,h2_pred,F1_pred,F2_pred,b1,b2",
               comments="")

    meta_path = prefix.with_name(prefix.name + "_meta.csv")
    with open(meta_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["key", "value"])
        for key, val in (("system", meta["system"]), ("plant", meta["plant"]),
                         ("seed", meta["seed"]), ("preview", int(meta["preview"])),
                         ("Ts", result.Ts), ("N", N), ("T", T),
                         ("sigma_F", meta["sigma_F"]), ("sigma_y", meta["sigma_y"]),
                         ("bias3", W_TRUE[0]), ("bias4", W_TRUE[1]),
                         ("d0_3", D0[0]), ("d0_4", D0[1]),
                         ("nx_base", meta["nx_base"])):
            writer.writerow([key, val])
    return (prefix.with_name(prefix.name + "_series.csv"),
            prefix.with_name(prefix.name + "_horizon.csv"), meta_path)


def load_csvs(prefix):
    """Load the CSV triple written by write_csvs into (series, horizon, meta)."""
    prefix = Path(prefix)
    series = np.genfromtxt(prefix.with_name(prefix.name + "_series.csv"),
                           delimiter=",", names=True)
    horizon = np.genfromtxt(prefix.with_name(prefix.name + "_horizon.csv"),
                            delimiter=",", names=True)
    meta = {}
    with open(prefix.with_name(prefix.name + "_meta.csv")) as fh:
        for row in csv.DictReader(fh):
            meta[row["key"]] = row["value"]
    for key in ("seed", "preview", "N", "T", "nx_base"):
        meta[key] = int(meta[key])
    for key in ("Ts", "sigma_F", "sigma_y", "bias3", "bias4", "d0_3", "d0_4"):
        meta[key] = float(meta[key])
    return series, horizon, meta


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _draw_frame(fig, axes, series, horizon, meta, k):
    """Draw one animation frame: estimate + uncertainty so far, and the MPC's
    planned input / predicted output horizon at sample k against the reference
    window it optimized (preview)."""
    Ts, N, T = meta["Ts"], meta["N"], meta["T"]
    t = series["t"]
    t_w = t[k] + (np.arange(N) + 1) * Ts             # absolute horizon times
    i_w = np.minimum(k + 1 + np.arange(N), T)        # reference window indices
    rows = horizon[horizon["k"] == k]
    h_pred = np.stack([rows["h1_pred"], rows["h2_pred"]])
    u_plan = np.stack([rows["F1_pred"], rows["F2_pred"]])
    tube = np.stack([rows["b1"], rows["b2"]])

    for i, (z_col, hat_col, y_col) in enumerate(
            (("z1", "h1_hat", "y1"), ("z2", "h2_hat", "y2"))):
        ax = axes[0, i]
        ax.plot(t, series[f"r{i + 1}"], "k--", linewidth=1.0, alpha=0.5,
                label="reference")
        ax.plot(t[:k + 1], series[z_col][:k + 1], color="C0", linewidth=1.4,
                label="true level")
        ax.plot(t[:k + 1], series[y_col][:k + 1], ".", color="0.6",
                markersize=2.5, alpha=0.6, label="measurement")
        ax.plot(t[:k + 1], series[hat_col][:k + 1], color="C2", linewidth=1.2,
                label="KF estimate")
        sig = series[f"sz{i + 1}"][0]
        ax.fill_between(t[:k + 1], series[hat_col][:k + 1] - 2 * sig,
                        series[hat_col][:k + 1] + 2 * sig,
                        color="C2", alpha=0.15, linewidth=0, label="estimate $\\pm 2\\sigma$")
        ax.plot(t_w, h_pred[i], color="C3", linewidth=1.6, marker=".",
                markersize=3, label="MPC prediction")
        ax.fill_between(t_w, h_pred[i] - 2 * tube[i], h_pred[i] + 2 * tube[i],
                        color="C3", alpha=0.15, linewidth=0,
                        label="prediction $\\pm 2\\sigma$")
        if meta["preview"]:
            ax.plot(t_w, series[f"r{i + 1}"][i_w], color="red", linestyle="--",
                    linewidth=1.4, label="reference window")
        ax.axvline(t[k], color="0.3", linewidth=0.8, alpha=0.6)
        lo = min(series[f"r{i + 1}"].min(), series[z_col].min()) - 1.5
        hi = max(series[f"r{i + 1}"].max(), series[z_col].max()) + 1.5
        ax.set(xlim=(t[0], t[-1] + N * Ts), ylim=(lo, hi),
               ylabel=f"$h_{i + 1}$ [cm]")
        ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for j, u_col in enumerate(("u1", "u2")):
        color = f"C{j}"
        ax.stairs(series[u_col][:k + 1], t[:k + 2], color=color,
                  linewidth=1.4, baseline=None, label=f"applied $F_{j + 1}$")
        ax.stairs(u_plan[j], t[k] + np.arange(N + 1) * Ts, color=color,
                  linewidth=1.2, linestyle="--", alpha=0.8, baseline=None,
                  label=f"planned $F_{j + 1}$")
    for bound in U0 + np.array([0.0, 25.0]):
        ax.axhline(bound, color="k", linestyle=":", linewidth=1.0)
    ax.axvline(t[k], color="0.3", linewidth=0.8, alpha=0.6)
    u_hi = max(1.3 * np.nanmax(series["u1"]), 1.3 * np.nanmax(series["u2"]))
    ax.set(xlim=(t[0], t[-1] + N * Ts), ylim=(0.0, u_hi),
           xlabel="t [s]", ylabel="pump flow [cm$^3$/s]")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    true = np.array([meta["d0_3"] + meta["bias3"], meta["d0_4"] + meta["bias4"]])
    d0 = np.array([meta["d0_3"], meta["d0_4"]])
    for j, col in enumerate(("d3_hat", "d4_hat")):
        color = f"C{j}"
        ax.axhline(true[j], color=color, linestyle="--", linewidth=1.2,
                   label=f"true $F_{j + 3}$ inflow")
        ax.axhline(d0[j], color=color, linestyle=":", linewidth=1.0,
                   label=f"nominal $F_{j + 3}$")
        if not np.isnan(series[col]).all():
            ax.plot(t[:k + 1], series[col][:k + 1], color=color, linewidth=1.3,
                    label=f"estimated $F_{j + 3}$")
            sig = series[f"sd{j + 3}"][0]
            ax.fill_between(t[:k + 1], series[col][:k + 1] - 2 * sig,
                            series[col][:k + 1] + 2 * sig,
                            color=color, alpha=0.15, linewidth=0)
    if np.isnan(series["d3_hat"]).all():
        ax.text(0.03, 0.05, "standard KF: no bias states\n(steady-state offset remains)",
                transform=ax.transAxes, fontsize=8, color="0.35")
    ax.axvline(t[k], color="0.3", linewidth=0.8, alpha=0.6)
    ax.set(xlim=(t[0], t[-1] + N * Ts),
           ylim=(min(d0.min(), true.min()) - 4, max(d0.max(), true.max()) + 4),
           xlabel="t [s]", ylabel="disturbance inflow [cm$^3$/s]")
    ax.grid(alpha=0.3)

    fig.suptitle(f"{meta['system']} - {meta['plant']} plant - "
                 f"t = {t[k]:.0f} s (preview horizon {N * Ts:.0f} s)", y=0.99)


def _frame_figure(series, horizon, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.8), dpi=100)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return fig, axes, plt


def _add_legend(fig, axes):
    seen, handles, labels = set(), [], []
    for ax in axes.flat:
        for h, lbl in zip(*ax.get_legend_handles_labels()):
            if lbl not in seen:
                seen.add(lbl)
                handles.append(h)
                labels.append(lbl)
    fig.legend(handles, labels, loc="upper center", ncols=7, fontsize=6.5,
               frameon=False, bbox_to_anchor=(0.5, 0.955))


def animate(prefix, out=None, fps=FPS, stride=1):
    """Render the CSV triple at <prefix> to <prefix>.mp4 (ffmpeg via
    imageio-ffmpeg) or <prefix>.gif (Pillow fallback). Returns the path."""
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    series, horizon, meta = load_csvs(prefix)
    fig, axes, plt = _frame_figure(series, horizon, meta)
    _draw_frame(fig, axes, series, horizon, meta, 0)
    _add_legend(fig, axes)

    def update(k):
        for ax in axes.flat:
            ax.clear()
        _draw_frame(fig, axes, series, horizon, meta, k)

    try:
        import imageio_ffmpeg
        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        writer = FFMpegWriter(fps=fps, codec="h264",
                              extra_args=["-pix_fmt", "yuv420p"])
        out = out or f"{prefix}.mp4"
    except ImportError:
        writer = PillowWriter(fps=fps)
        out = out or f"{prefix}.gif"

    frames = range(0, meta["T"], stride)
    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / fps)
    anim.save(out, writer=writer)
    plt.close(fig)
    return Path(out)


def snapshot(prefix, k, save):
    """Render frame k of the CSV triple at <prefix> to <save>.png/.pdf."""
    series, horizon, meta = load_csvs(prefix)
    fig, axes, plt = _frame_figure(series, horizon, meta)
    _draw_frame(fig, axes, series, horizon, meta, k)
    _add_legend(fig, axes)
    fig.savefig(f"{save}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{save}.pdf", bbox_inches="tight")
    plt.close(fig)
    return Path(f"{save}.png")


# ---------------------------------------------------------------------------
# Checks & driver
# ---------------------------------------------------------------------------

def check():
    """Cross-checks for the recorded runs and the CSV round-trip."""
    # (i) determinism with record=True.
    a = simulate("P5 analytic + offset-free", seed=ANIM_SEED)
    b = simulate("P5 analytic + offset-free", seed=ANIM_SEED)
    for key in ("z", "u", "z_pred", "u_pred", "w_hat"):
        assert np.array_equal(getattr(a, key), getattr(b, key)), \
            f"recorded run not deterministic in {key}"

    # (ii) constant reference: preview window == tiled reference, so the runs
    # must be bit-identical (covers the window ordering and end padding).
    r_const = np.tile(steady_state().h[:2], (T_ANIM + 1, 1)).T
    pa = simulate("P5 analytic", seed=ANIM_SEED, preview=True, reference=r_const)
    pb = simulate("P5 analytic", seed=ANIM_SEED, preview=False, reference=r_const)
    assert np.array_equal(pa.u, pb.u) and np.array_equal(pa.z, pb.z), \
        "preview changes the run under a constant reference"

    # (iii) prediction tube widens monotonically and starts at the estimate sigma.
    assert np.all(np.diff(a.tube, axis=1) >= -1e-12), "tube not monotone"
    assert np.allclose(a.tube[:, 0], a.sig_y, rtol=1e-8), "tube[0] != sig_y"
    assert np.all(a.sig_y < a.sig_innov), "filter should shrink output sigma"

    # (iv) CSV round-trip preserves the data.
    tmp = RESULTS_DIR / "_check_tmp"
    paths = write_csvs(tmp, a)
    series, horizon, meta = load_csvs(tmp)
    assert np.allclose(series["z1"], a.z[0]), "series z1 mismatch"
    assert np.allclose(series["h1_hat"], a.meta["z_est"][0]), "series h1_hat mismatch"
    rows = horizon[horizon["k"] == 7]
    assert np.allclose(rows["h2_pred"], a.z_pred[1, :, 7]), "horizon h2_pred mismatch"
    assert meta["system"] == a.meta["system"] and meta["N"] == a.z_pred.shape[1]
    for path in paths:
        path.unlink()
    tmp = tmp.with_name(tmp.name + ".gif")
    print("checks passed: determinism with record, constant-reference preview, "
          "tube properties, CSV round-trip")


def main(systems=None, plants=("nonlinear",), seed=ANIM_SEED, fps=FPS):
    check()
    RESULTS_DIR.mkdir(exist_ok=True)
    systems = systems or [s.label for s in design_systems(TS)]
    for plant in plants:
        for system_label in systems:
            slug = system_label.lower().replace(" + ", "_").replace(" ", "_")
            prefix = RESULTS_DIR / f"anim_{plant}_{slug}"
            result = simulate(system_label, plant_kind=plant, seed=seed)
            write_csvs(prefix, result)
            video = animate(prefix, fps=fps)
            print(f"{system_label:32s} {plant:10s} -> {video.name}")
            if system_label == "P5 analytic + offset-free":
                snapshot(prefix, 38, RESULTS_DIR / f"anim_{plant}_{slug}_k038")
                snapshot(prefix, 45, RESULTS_DIR / f"anim_{plant}_{slug}_k045")
    print(f"\nartifacts written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
