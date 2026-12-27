from pathlib import Path
import os
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

P = Path(os.environ.get("RASP_WORK", Path(__file__).resolve().parents[1]))
f = P / "data/width.csv"
d = {
    (int(r["seed"]), int(r["width"]), int(r["step"])): float(r["test_mse"])
    for r in csv.DictReader(f.open())
}
W = [8, 16, 32, 64, 128, 256, 512]
V = [32, 64, 256]
B = [100, 200, 1000, 5000]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 17,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.labelsize": 21,
        "axes.linewidth": 1.6,
        "xtick.labelsize": 15,
        "ytick.labelsize": 16,
        "legend.fontsize": 17,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
fig, axs = plt.subplots(1, 4, figsize=(18.5, 4.8))
fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.77, wspace=0.38)
seedcolors = ["#559CCA", "#B58A42", "#949494"]
seedstyles = ["--", "-.", ":"]
for ax, k in zip(axs, B):
    vals = np.array([[d[s, w, k] for w in W] for s in range(3)])
    for s in range(3):
        ax.plot(W, vals[s], color=seedcolors[s], ls=seedstyles[s], lw=1.7, alpha=0.65)
    mean = vals.mean(0)
    j = mean.argmin()
    ax.plot(W, mean, color="#222222", lw=3)
    ax.plot(W[j], mean[j], "o", ms=9, mfc="white", mec="#222222", mew=2)
    ax.annotate(
        f"$M={W[j]}$",
        (W[j], mean[j]),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=15,
    )
    lo, hi = vals.min(), vals.max()
    pad = (hi - lo) * 0.14
    ax.set_ylim(max(0, lo - pad), hi + pad)
    ax.set_xscale("log", base=2)
    ax.set_xticks(W, labels=W)
    ax.tick_params(axis="x", labelsize=13)
    ax.set_xlabel("Width $M$")
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    ax.text(
        0.96,
        0.95,
        f"$k={k:,}$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=19,
    )
axs[0].set_ylabel("Test MSE")
for i, ax in enumerate(axs.flat):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)
    ax.tick_params(width=1.4)
    ax.text(-0.13, 1.12, chr(65 + i), transform=ax.transAxes, fontsize=22)
fig.legend(
    handles=[
        Line2D([0], [0], color=seedcolors[s], ls=seedstyles[s], lw=2, label=f"Seed {s}")
        for s in range(3)
    ]
    + [
        Line2D([0], [0], color="#222222", lw=3, label="Mean"),
        Line2D(
            [0],
            [0],
            color="#222222",
            marker="o",
            mfc="white",
            ls="None",
            ms=9,
            label="Mean minimum",
        ),
    ],
    loc="upper center",
    bbox_to_anchor=(0.53, 0.997),
    ncol=5,
    frameon=False,
)
for ext in ["pdf", "png"]:
    fig.savefig(
        P / "outputs" / f"width_test_budget.{ext}", dpi=300, bbox_inches="tight"
    )
