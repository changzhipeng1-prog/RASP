"""Shared paper style."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

COLORS = {"intuition": "#B58A42", "s0": "#8C86A8", "spectrum": "#3C5488"}
LABELS = {
    "intuition": "Task proximity / width",
    "s0": "Initial residual",
    "spectrum": "RASP",
}
STYLES = {"intuition": (0, (7, 3)), "s0": (0, (8, 3, 2, 3)), "spectrum": "-"}
WIDTHS = {"intuition": 3.6, "s0": 4.2, "spectrum": 4.8}
ACCURACY = LinearSegmentedColormap.from_list(
    "paper_accuracy", ["#F6F7FA", "#D3DDEB", "#8CA6C9", "#3C5488"]
)


def apply():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "font.size": 20,
            "font.weight": "bold",
            "axes.labelsize": 23,
            "axes.labelweight": "bold",
            "xtick.labelsize": 20,
            "ytick.labelsize": 20,
            "legend.fontsize": 20,
            "axes.linewidth": 2.8,
            "xtick.major.width": 2.8,
            "ytick.major.width": 2.8,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.minorticks_off()
    ax.tick_params(direction="out", length=5)


def panel(ax, letter):
    ax.text(
        -0.14,
        1.13,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=26,
        fontweight="bold",
        clip_on=False,
    )


def save(fig, path):
    for ext in ["pdf", "png"]:
        fig.savefig(str(path) + "." + ext, dpi=300, bbox_inches="tight")
    plt.close(fig)
