"""Problem 11. Record Python MPC horizons during feedback on a MATLAB SDE plant.

Run animation.py to render the four observer designs. The CSVs contain the
complete recording and can also be rendered offline with animate or snapshot.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.mpc_experiment import Experiment
from common.report_export import publish
from problem11.problemformulation import RESULTS as RESULTS_DIR, simulate as simulate_controllers

FPS = 25


def record_run(engine, exp, design, experiment_id, plant, seed, preview=True):
    run = exp.settings["problem_11"][experiment_id]
    result, = simulate_controllers(engine, exp, plant, seed, [(experiment_id, run, design)],
                                   preview=preview, record=True)
    m = design.model
    meta = result.meta
    meta["z_est"] = m.Cz @ result.x_hat + m.z_s[:, None]
    meta["d0"] = exp.op["d"]
    meta["mean_flow"] = exp.op["d"][:, None] + exp.bias
    bounds = exp.regulator(run["controller"]).input_constraints
    if bounds:
        meta["pump_bounds"] = m.u_s[:, None] + np.column_stack((bounds.u_min, bounds.u_max))
    else:
        meta["pump_bounds"] = exp.pump_limits
    if design.nx_base < m.nx:
        meta["d_hat"] = exp.op["d"][:, None] + result.x_hat[design.nx_base:]
        meta["sig_d"] = result.sig_x[design.nx_base:]
    else:
        meta["d_hat"] = np.full((2, result.t.size), np.nan)
        meta["sig_d"] = np.full(2, np.nan)
    return result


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
        "d3_mean": meta["mean_flow"][0], "d4_mean": meta["mean_flow"][1],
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
        for key in ("experiment", "controller", "system", "plant", "seed", "nx_base"):
            writer.writerow([key, meta[key]])
        for key, val in (("preview", int(meta["preview"])), ("Ts", result.Ts), ("N", N),
                         ("T", T), ("d0_3", meta["d0"][0]), ("d0_4", meta["d0"][1])):
            writer.writerow([key, val])
        for i, (lower, upper) in enumerate(meta["pump_bounds"], 1):
            writer.writerow([f"F{i}_min", lower])
            writer.writerow([f"F{i}_max", upper])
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
    for key in ("Ts", "d0_3", "d0_4"):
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
    bounds = {float(meta[key]) for key in ("F1_min", "F1_max", "F2_min", "F2_max") if key in meta}
    for bound in sorted(bounds):
        ax.axhline(bound, color="k", linestyle=":", linewidth=1.0)
    ax.axvline(t[k], color="0.3", linewidth=0.8, alpha=0.6)
    u_hi = max(1.3 * np.nanmax(series["u1"]), 1.3 * np.nanmax(series["u2"]))
    ax.set(xlim=(t[0], t[-1] + N * Ts), ylim=(0.0, u_hi),
           xlabel="t [s]", ylabel="pump flow [cm$^3$/s]")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    if "d3_mean" in series.dtype.names:
        true = np.stack((series["d3_mean"], series["d4_mean"]))
    else:  # Previously recorded CSVs used a constant disturbance bias.
        true = np.array([np.full_like(t, meta[f"d0_{j}"] + float(meta[f"bias{j}"]))
                         for j in (3, 4)])
    d0 = np.array([meta["d0_3"], meta["d0_4"]])
    for j, col in enumerate(("d3_hat", "d4_hat")):
        color = f"C{j}"
        ax.step(t, true[j], where="post", color=color, linestyle="--", linewidth=1.2,
                   label=f"mean $F_{j + 3}$ inflow")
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
        ax.text(0.03, 0.05, "Ordinary filter has no inflow-bias states",
                transform=ax.transAxes, fontsize=8, color="0.35")
    ax.axvline(t[k], color="0.3", linewidth=0.8, alpha=0.6)
    ax.set(xlim=(t[0], t[-1] + N * Ts),
           ylim=(min(d0.min(), true.min()) - 4, max(d0.max(), true.max()) + 4),
           xlabel="t [s]", ylabel="disturbance inflow [cm$^3$/s]")
    ax.grid(alpha=0.3)

    fig.suptitle(f"{meta.get('controller', 'MPC')} — {meta['system']} — {meta['plant']} — "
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


def horizon_frames(prefix, indices, save):
    """Render two Tank 1 history/prediction frames for the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series, horizon, meta = load_csvs(prefix)
    t, Ts, N, T = series["t"], meta["Ts"], meta["N"], meta["T"]
    first, last = min(indices), max(indices)
    lo = max(t[0], t[first]-100)
    hi = min(t[-1]+N*Ts, t[last]+150)
    visible = (t >= lo) & (t <= hi)
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True,
                             figsize=(10, 3.5), layout="constrained")
    for ax, k in zip(axes, indices):
        rows = horizon[horizon["k"] == k]
        t_w = t[k]+(np.arange(N)+1)*Ts
        i_w = np.minimum(k+1+np.arange(N), T)
        history = (t[:k+1] >= lo)
        ax.plot(t[visible], series["r1"][visible], "k--", linewidth=1.0,
                alpha=0.6, label="Reference")
        ax.plot(t[:k+1][history], series["z1"][:k+1][history], color="C0",
                linewidth=1.4, label="True level")
        ax.plot(t_w, rows["h1_pred"], color="C3", marker=".", markersize=3,
                linewidth=1.4, label="MPC prediction")
        ax.fill_between(t_w, rows["h1_pred"]-2*rows["b1"],
                        rows["h1_pred"]+2*rows["b1"], color="C3", alpha=0.15,
                        linewidth=0, label="Prediction $\\pm 2\\sigma$")
        if meta["preview"]:
            ax.plot(t_w, series["r1"][i_w], color="red", linestyle="--",
                    linewidth=1.2, label="Reference window")
        ax.axvline(t[k], color="0.3", linewidth=0.8)
        ax.set_title(f"t = {t[k]:.0f} s")
        ax.set_xlabel("Time [s]")
        ax.set_xlim(lo, hi)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$h_1$ [cm]")
    axes[0].legend(fontsize="small")
    fig.savefig(f"{save}.pdf", bbox_inches="tight")
    fig.savefig(f"{save}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return Path(f"{save}.pdf")


# ---------------------------------------------------------------------------
# Checks & driver
# ---------------------------------------------------------------------------

def main(experiment_id="exp_3", plant="nonlinear_sde", system=None):
    import matlab.engine

    exp = Experiment()
    cfg = exp.settings["problem_11"]
    seed = int(np.random.SeedSequence(cfg["base_seed"]).spawn(1)[0].generate_state(1)[0])
    RESULTS_DIR.mkdir(exist_ok=True)
    designs = exp.designs if system is None else [next(d for d in exp.designs if d.label == system)]
    with matlab.engine.start_matlab() as engine:
        for design in designs:
            slug = design.label.lower().replace(" + ", "_").replace(" ", "_")
            prefix = RESULTS_DIR / f"anim_{experiment_id}_{plant}_{slug}"
            result = record_run(engine, exp, design, experiment_id, plant, seed)
            write_csvs(prefix, result)
            video = animate(prefix)
            frames = None
            if design.nx_base < design.model.nx:
                step = exp.reference_steps()[0]
                before, after = max(step-2, 0), min(step+5, result.u.shape[1]-1)
                snapshot(prefix, before, f"{prefix}_preview")
                snapshot(prefix, after, f"{prefix}_response")
                frames = horizon_frames(prefix, (before, after), f"{prefix}_frames")
            if (experiment_id == "exp_3" and plant == "nonlinear_sde"
                    and design.label == "P5 analytic + offset-free"):
                if video.suffix != ".mp4":
                    raise RuntimeError("The report movie requires imageio-ffmpeg or system FFmpeg")
                publish(11, video, name="mpc-preview.mp4")
                publish(11, frames, name="horizon-frames.pdf")
            print(video)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("exp_1", "exp_2", "exp_3"), default="exp_3")
    parser.add_argument("--plant", choices=("linear_sde", "nonlinear_sde"), default="nonlinear_sde")
    parser.add_argument("--system", help="render one observer design, e.g. 'P5 analytic + offset-free'")
    args = parser.parse_args()
    main(args.experiment, args.plant, args.system)
