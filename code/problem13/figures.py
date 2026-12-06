"""Render the weekly market comparison from its saved MATLAB trajectories."""
import numpy as np


def render(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(folder / "closed_loop.npz") as data:
        fig, axes = plt.subplots(5, 1, figsize=(11, 10), sharex=True, layout="constrained",
                                 height_ratios=[0.75, 1, 1, 1, 1])
        hours, prices = data["market_hours"], data["price"]
        axes[0].step(hours, prices, where="post", color="0.2")
        axes[0].set_ylabel("Price\n[DKK/kWh]")
        axes[1].set_ylabel("Total pumping\n[cm³/s]")
        for ax, tank in zip(axes[2:4], (1, 2)):
            ax.axhspan(*data["band"], color="#d9e8e0", alpha=0.65)
            ax.set_ylabel(f"Tank {tank}\n[cm]")
        for i, (label, color, style) in enumerate(zip(
                data["policy"], ("#0072b2", "#d55e00", "#444444"), ("-", "--", ":"))):
            axes[1].stairs(data["pump"][i].sum(axis=0), hours, baseline=None,
                           color=color, linestyle=style, label=label, linewidth=1.4)
            for j, ax in enumerate(axes[2:4]):
                ax.plot(hours, data["level"][i, j], color=color, linestyle=style)
            axes[4].plot(hours, np.r_[0, data["earnings"][i].cumsum()], color=color,
                         linestyle=style)
        axes[4].set_ylabel("Cumulative net\nearnings [DKK]")
        axes[4].set_xlabel("Market time [h]")
        axes[4].set_xticks(np.arange(0, hours[-1]+1, 24))
        for ax in axes:
            ax.set_xlim(0, hours[-1])
            ax.grid(axis="x", alpha=0.2)
        fig.legend(*axes[1].get_legend_handles_labels(), loc="outside upper center",
                   ncol=3, frameon=False)
        fig.savefig(folder / "arbitrage.pdf")
        fig.savefig(folder / "arbitrage.png", dpi=170)
        plt.close(fig)
