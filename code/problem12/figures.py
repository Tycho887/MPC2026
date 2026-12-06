"""Figures, tables and H.264 replay from the recorded Problem 12 experiments."""
import csv
from pathlib import Path
from shutil import which

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np

BLUE, RED, GREEN = "#14658a", "#b34a22", "#306f48"


def csv_table(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save(fig, prefix):
    for suffix in (".png", ".pdf"):
        fig.savefig(prefix.with_suffix(suffix), dpi=160)
    plt.close(fig)


def identification(out, fit, dt, mass_per_cm):
    true, fitted = fit["true_parameters"], fit["fitted_parameters"]
    csv_table(out/"parameter_errors.csv",
              ["parameter", "unit", "yaml_truth", "estimated", "signed_error", "error_percent",
               "approx_log_standard_error", "weak_identification"],
              zip(fit["parameter_names"], fit["parameter_units"], true, fitted, fitted-true,
                  100*(fitted/true-1), fit["log_parameter_se"], fit["weak_identification"]))
    csv_table(out/"validation_metrics.csv", ["model", "h1_rmse_cm", "h2_rmse_cm", "mean_joint_nll"],
              [(name, *fit[name+"_prediction_rmse"], float(fit[name+"_mean_nll"])) for name in ("true", "fitted")])
    t = np.arange(fit["validation_y"].shape[1])*dt
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.8), sharex=True, layout="constrained")
    for i, (level, residual) in enumerate(axes):
        level.plot(t, fit["validation_y"][i], ".", ms=2.5, color="0.65", label="Measurement")
        level.plot(t, fit["true_prior_y"][i], color=BLUE, label="True parameters")
        level.plot(t, fit["fitted_prior_y"][i], "--", color=RED, label="Fitted parameters")
        level.set_ylabel(f"$h_{i+1}$ [cm]")
        residual.plot(t, fit["fitted_innovation"][i], lw=0.8, color=GREEN)
        residual.axhline(0, color="0.5", lw=0.6)
        residual.set_ylabel("Innovation [cm]")
    axes[0,0].set_title("Held-out one-step prediction")
    axes[0,1].set_title("Measured minus fitted prediction")
    axes[0,0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    save(fig, out/"validation")

    fig, axes = plt.subplots(2, 2, figsize=(10, 5.8), sharex=True, layout="constrained")
    for i, ax in enumerate(axes.flat):
        if i < 2:
            ax.plot(t, fit["validation_y"][i], ".", color="0.65", ms=2.5, label="Measurement")
        ax.plot(t, fit["validation_mass"][i]/mass_per_cm[i], color=BLUE, label="MATLAB truth")
        ax.plot(t, fit["true_posterior"][i]/mass_per_cm[i], "--", color=RED, label="CD-EKF")
        ax.set_ylabel(f"$h_{i+1}$ [cm]")
    axes[0,0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.suptitle("Open-loop CD-EKF with nominal mean inflows")
    save(fig, out/"open_loop_estimator")


def estimates(out, loop):
    t, scale = loop["t"], loop["mass_per_cm"][:, None]
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), sharex=True, layout="constrained")
    for i, ax in enumerate(axes.flat):
        if i < 4:
            truth = loop["nmpc_mass"][i]/scale[i]
            estimated = loop["nmpc_estimate"][i]/scale[i]
            sd = np.sqrt(loop["nmpc_covariance"][:, i, i])/scale[i]
            ax.set_ylabel(f"$h_{i+1}$ [cm]")
            if i < 2:
                ax.plot(t, loop["nmpc_y"][i], ".", ms=2.4, color="0.65", label="Measurement")
        else:
            truth = loop["mean_flow"][i-4]
            estimated = loop["nmpc_estimate"][i]
            sd = np.sqrt(loop["nmpc_covariance"][:, i, i])
            ax.set_ylabel(f"Mean $F_{i-1}$ [cm³/s]")
            ax.set_xlabel("Time [s]")
        ax.fill_between(t, estimated-2*sd, estimated+2*sd, color=RED, alpha=0.15)
        ax.plot(t, truth, color=BLUE, label="MATLAB truth", drawstyle="steps-post" if i >= 4 else "default")
        ax.plot(t, estimated, "--", color=RED, label="CD-EKF")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Closed-loop state estimates with ±2 posterior standard deviations")
    save(fig, out/"estimator")


def setup_axes(loop):
    fig, axes = plt.subplots(3, 2, figsize=(10.4, 7.2), sharex=True, layout="constrained")
    for i, ax in enumerate(axes.flat):
        ax.grid(axis="y", alpha=0.2)
        ax.set_ylabel(f"$h_{i+1}$ [cm]" if i < 4 else f"$F_{i-3}$ [cm³/s]")
        if i < 2:
            ax.axhspan(*loop["height_band"][i], color=GREEN, alpha=0.12, label="Soft height band")
            ax.step(loop["t"], loop["reference"][i], where="post", color="0.18", ls=":", label="Reference")
        if i >= 4:
            for limit in loop["pump_bounds"][i-4]:
                ax.axhline(limit, color="0.4", ls=":", lw=0.9)
            ax.set_xlabel("Time [s]")
    return fig, axes


def trajectory(out, loop):
    fig, axes = setup_axes(loop)
    for i, ax in enumerate(axes.flat):
        for name, label, color, style in (("nmpc", "NMPC", BLUE, "-"), ("linear", "Linear MPC", RED, "--")):
            if i < 4:
                ax.plot(loop["t"], loop[name+"_mass"][i]/loop["mass_per_cm"][i],
                        style, color=color, label=label)
            else:
                ax.stairs(loop[name+"_u"][i-4], loop["t"], baseline=None, color=color, ls=style)
    axes[0,0].legend(fontsize=8, ncols=2)
    fig.suptitle("Four-tank tracking on the nonlinear MATLAB SDE")
    save(fig, out/"trajectories")


def metrics(out, loop):
    rows = []
    for name in ("nmpc", "linear"):
        levels = loop[name+"_mass"][:2]/loop["mass_per_cm"][:2,None]
        error = loop["reference"]-levels
        low, high = loop["height_band"].T
        violation = np.maximum(np.maximum(low[:,None]-levels, levels-high[:,None]), 0)
        tail_samples = max(1, round(0.1*len(loop["t"])))
        rows.extend((name, i+1, np.sqrt(np.mean(error[i]**2)), error[i,-tail_samples:].mean(),
                     violation[i].max(), np.mean(violation[i]>0),
                     max(loop[name+"_lower_slack"][:,i].max(), loop[name+"_upper_slack"][:,i].max()))
                    for i in range(2))
    csv_table(out/"performance.csv", ["controller", "tank", "tracking_rmse_cm", "final_offset_cm",
              "max_realized_violation_cm", "fraction_samples_outside_band", "max_planned_slack_cm"], rows)


def movie(out, loop):
    encoder = which("ffmpeg")
    if encoder is None:
        from imageio_ffmpeg import get_ffmpeg_exe
        encoder = get_ffmpeg_exe()
    matplotlib.rcParams["animation.ffmpeg_path"] = encoder
    t, scale = loop["t"], loop["mass_per_cm"]
    dt = t[1]-t[0]
    truth = loop["nmpc_mass"]/scale[:,None]
    estimated = loop["nmpc_estimate"][:4]/scale[:,None]
    planned = loop["nmpc_mass_plan"]/scale[None,:,None]
    pump, pump_plan = loop["nmpc_u"], loop["nmpc_pump_plan"]
    N = pump_plan.shape[2]
    fig, axes = setup_axes(loop)
    axes[0,0].set_xlim(t[0], t[-1]+N*dt)
    artists = []
    for i, ax in enumerate(axes.flat):
        drawstyle = "default" if i < 4 else "steps-post"
        history, = ax.plot([], [], color=BLUE, label="True height" if i < 4 else "Applied flow", drawstyle=drawstyle)
        forecast, = ax.plot([], [], "--", color=RED, label="NMPC horizon", drawstyle=drawstyle)
        estimate, = ax.plot([], [], ":", color=GREEN, label="CD-EKF")
        marker = ax.axvline(t[0], lw=0.8, color="0.45")
        if i < 4:
            values = [truth[i], estimated[i], planned[:,i].ravel()]
            if i < 2:
                values.extend([loop["reference"][i], loop["height_band"][i]])
            lo, hi = min(v.min() for v in values), max(v.max() for v in values)
        else:
            lo, hi = loop["pump_bounds"][i-4]
        pad = max((hi-lo)*0.1, 0.25)
        ax.set_ylim(lo-pad, hi+pad)
        artists.append((history, forecast, estimate, marker))
    axes[0,0].legend(fontsize=7, ncols=2, loc="upper left")
    title = fig.suptitle(" ")
    writer = FFMpegWriter(fps=15, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    # Publish a playable file only once encoding finishes.
    tmp = out/"nmpc.partial.mp4"
    with writer.saving(fig, str(tmp), dpi=100):
        for k, now in enumerate(t):
            horizon_t = now + dt*np.arange(N+1)
            for i, (history, forecast, estimate, marker) in enumerate(artists):
                marker.set_xdata([now, now])
                if i < 4:
                    history.set_data(t[:k+1], truth[i,:k+1])
                    estimate.set_data(t[:k+1], estimated[i,:k+1])
                    if k < len(t)-1:
                        forecast.set_data(horizon_t, planned[k,i])
                else:
                    # A held input is known from its application to the next measurement.
                    j = i-4
                    held = pump[j,:k]
                    history.set_data(t[:k+1] if k else [], np.r_[held, held[-1]] if k else [])
                    if k < len(t)-1:
                        forecast.set_data(horizon_t, np.r_[pump_plan[k,j], pump_plan[k,j,-1]])
                if k == len(t)-1:
                    forecast.set_data([], [])
            title.set_text(f"NMPC on the nonlinear MATLAB plant    |    {now:.0f} s")
            writer.grab_frame()
    plt.close(fig)
    tmp.replace(out/"nmpc.mp4")


def render(out: Path):
    with np.load(out/"identification.npz") as fit, np.load(out/"closed_loop.npz") as loop:
        np.testing.assert_array_equal(fit["fitted_parameters"], loop["fitted_parameters"])
        identification(out, fit, np.diff(loop["t"][:2])[0], loop["mass_per_cm"])
        # Unpack the compressed arrays once for the multi-frame renderer.
        record = dict(loop)
    estimates(out, record)
    trajectory(out, record)
    metrics(out, record)
    movie(out, record)
