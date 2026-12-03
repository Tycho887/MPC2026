"""Array-based prediction plotting shared by the MPC problem scripts.

One public function, `plot_predictions`, taking plain arrays/dicts so the
MPC framework in `common/MPC.py` stays free of plotting and exam specifics.
"""
from __future__ import annotations

import numpy as np


def plot_predictions(t, states, inputs, setpoint, *, input_bounds=None,
                     output_band=None, z_labels=None, u_labels=None,
                     title=None, save=None):
    """Plot predicted outputs and inputs for a set of systems in one figure.

    Parameters
    ----------
    t : (N+1,) array
        Time vector; also the stair edges for the input trajectories.
    states : dict[str, (nz, N+1) array]
        Predicted output trajectory per system (label -> values).
    inputs : dict[str, (nu, N) array]
        Predicted input trajectory per system, held over each interval.
    setpoint : (nz, N+1) array
        Reference trajectory, drawn dashed.
    input_bounds : (nu, 2) array, optional
        [min, max] per input channel, drawn as dashed lines.
    output_band : (nz, 2) array, optional
        [min, max] per output channel, drawn as a shaded band.
    z_labels, u_labels : list of str, optional
        Axis labels per output/input channel (default "z1..", "u1..").
    title : str, optional
        Figure suptitle.
    save : str or Path, optional
        Path prefix; writes `<save>.png` (200 dpi) and `<save>.pdf`.

    Returns the matplotlib Figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(states)
    colors = [f"C{k}" for k in range(len(labels))]
    nz = np.asarray(setpoint).shape[0]
    nu = np.asarray(next(iter(inputs.values()))).shape[0]
    rows = max(nz, nu)
    z_labels = z_labels or [f"z{i + 1}" for i in range(nz)]
    u_labels = u_labels or [f"u{j + 1}" for j in range(nu)]

    fig, axes = plt.subplots(rows, 2, sharex=True, squeeze=False,
                             figsize=(11, 3.0 * rows))
    for i in range(nz):
        ax = axes[i, 0]
        if output_band is not None:
            ax.axhspan(output_band[i, 0], output_band[i, 1],
                       color="0.85", zorder=0, label="soft band")
        ax.plot(t, setpoint[i], "k--", linewidth=1.2, label="setpoint")
        for label, color in zip(labels, colors):
            ax.plot(t, np.asarray(states[label])[i], color=color, linewidth=1.4,
                    label=label)
        ax.set_ylabel(z_labels[i])
        ax.grid(alpha=0.3)
    for j in range(nu):
        ax = axes[j, 1]
        if input_bounds is not None:
            ax.axhline(input_bounds[j, 0], color="k", linestyle="--", linewidth=1.0)
            ax.axhline(input_bounds[j, 1], color="k", linestyle="--", linewidth=1.0,
                       label="bounds")
        for label, color in zip(labels, colors):
            ax.stairs(np.asarray(inputs[label])[j], t, color=color, linewidth=1.4,
                      baseline=None, label=label)
        ax.set_ylabel(u_labels[j])
        ax.grid(alpha=0.3)
    for i in range(nz, rows):
        axes[i, 0].axis("off")
    for j in range(nu, rows):
        axes[j, 1].axis("off")
    for ax in axes[-1, :]:
        ax.set_xlabel("t [s]")

    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center",
               ncols=min(len(legend_labels), 5), fontsize="small",
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    if title:
        fig.suptitle(title, y=1.04)
    fig.tight_layout()

    if save is not None:
        fig.savefig(f"{save}.png", dpi=200, bbox_inches="tight")
        fig.savefig(f"{save}.pdf", bbox_inches="tight")
    return fig
