"""Plot settings and drawing functions shared by the notebooks."""

from pathlib import Path

import matplotlib.pyplot as plt

from spectra import SERS_GRID

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 7,
    "font.family": "Arial",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "mathtext.default": "regular",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})
Path("figures").mkdir(exist_ok=True)


def label_panels(axes, letters, x=-0.15):
    for ax, letter in zip(axes, letters):
        ax.text(x, 1.05, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")


def plot_medoids(ax, traces, peaks, label):
    window = (SERS_GRID >= 600) & (SERS_GRID <= 1800)
    for y, color, name in traces:
        ax.plot(SERS_GRID[window], y[window], color=color, lw=0.8, label=name)
    positions, heights = peaks
    shown = (positions >= 600) & (positions <= 1800)
    ax.vlines(positions[shown], 0, 0.3 * heights[shown], color="black", lw=0.8,
              transform=ax.get_xaxis_transform(), label=label)
    ax.set(xlim=(600, 1800), yticks=[], xlabel="Raman shift (cm$^{-1}$)",
           ylabel="Norm. intensity (a.u.)")
    ax.legend(loc="upper left", frameon=False)


def plot_scores(ax, groups, labels, ylabel):
    boxes = ax.boxplot(
        groups,
        tick_labels=labels,
        widths=0.6,
        patch_artist=True,
        showmeans=True,
        medianprops={"color": "white"},
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"},
    )
    for box, color in zip(boxes["boxes"], ["blue", "red"]):
        box.set(facecolor=color, edgecolor=color)
    ax.axhline(0, color="gray", lw=0.6, ls=":")
    ax.set_ylabel(ylabel)


def plot_shifts(fig, ax, shifts, limit):
    image = ax.imshow(shifts, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(shifts.shape[1]), shifts.columns, rotation=90)
    ax.set_yticks(range(len(shifts)), shifts.index)
    ax.set_ylabel("Sample")
    fig.colorbar(image, ax=ax, label=r"$\Delta$ mean score")
