"""Generate the Sine-Gordon size sensitivity panels and section 4.2 aggregate rows."""

from pathlib import Path
import os
import csv, json
import paper_style as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

B = Path(os.environ.get("RASP_WORK", Path(__file__).resolve().parents[1]))
e = B / "data"
paper = B.parents[1]
a = list(csv.DictReader((e / "sg_subset_sweep.csv").open()))
data = json.loads((e / "pools.json").read_text())
random = json.loads((e / "sg_xavier_control.json").read_text())
methods = ["intuition", "s0", "spectrum"]
names = ["Proximity", r"$s_0$", "RASP"]
c = {**S.COLORS, "spectrum": "#D71946"}
ls = {**S.STYLES, "spectrum": (0, (5, 2))}
factors = ["source_coefficient", "source_function", "network_width"]
S.apply()
plt.rcParams.update(
    {
        "mathtext.default": "bf",
        "axes.linewidth": 2.3,
        "axes.labelsize": 21,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
    }
)


def save(fig, name):
    S.save(fig, B / "outputs" / name)


def acc(ax, op, k, f, main=False):
    r = [
        x
        for x in a
        if x["seed"] == "mean"
        and x["opt"] == op
        and x["pool"] == f
        and int(x["k"]) == k
    ]
    xx = [int(x["N"]) for x in r]
    for i, m in enumerate(methods):
        ax.plot(
            xx,
            [100 * float(x[m + "_acc"]) for x in r],
            color=c[m],
            ls=ls[m],
            lw=3.5,
            marker=["^", "s", "o"][i],
            ms=[8, 10, 7][i],
            mfc="white" if m == "s0" else c[m],
            mew=2,
        )
    ax.set_ylim(-4, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(xx if main or len(xx) < 6 else xx[::2])
    S.clean(ax)


def legend(handles, x, n, fs):
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(x, 1),
        ncol=n,
        frameon=False,
        fontsize=fs,
        columnspacing=1,
        handlelength=2.1,
        handletextpad=0.5,
    )


lines = [
    Line2D([], [], color=c[m], ls=ls[m], lw=3.6, label=l)
    for m, l in zip(methods, names)
]
fig, axs = plt.subplots(2, 2, figsize=(16, 9.6))
fig.subplots_adjust(
    top=0.84, bottom=0.095, left=0.067, right=0.987, hspace=0.35, wspace=0.28
)
legend(lines, 0.27, 3, 17)
legend(
    [
        Line2D([], [], color=color, ls=style, lw=width, label=label)
        for color, style, width, label in [
            ("black", "--", 3, "Random"),
            ("#adadaf", "-", 2.7, "Other pre-trained"),
            (c["spectrum"], ls["spectrum"], 4, "RASP selection"),
        ]
    ],
    0.783,
    3,
    16,
)
for i, fac in enumerate(factors[:2]):
    ax, curve = axs[i]
    acc(ax, "GD", 200, fac, True)
    ax.set_ylabel("Accuracy (%)")
    key = "GD-" + fac + "-sine_gordon"
    group = [x for x in data[key]["candidates"] if x["seed"] == 0]
    best = min(group, key=lambda x: x["log_score_exponential"][200])

    for x in group:
        if x is not best:
            curve.plot(x["curve"], lw=2.2, color="#aaaaaf", alpha=0.75)
    curve.plot(random[key]["curves"][0], lw=3.6, ls="--", color="black")
    curve.plot(best["curve"], lw=4.4, ls=ls["spectrum"], color=c["spectrum"])
    limits, ticks = (
        ((8e-5, 4), [1e-4, 1e-3, 1e-2, 1e-1, 1])
        if i == 0
        else ((0.03, 10), [0.1, 1, 10])
    )
    curve.set(
        yscale="log",
        xlim=(0, 200),
        xticks=[0, 50, 100, 150, 200],
        ylim=limits,
        yticks=ticks,
    )
    if os.getenv("RASP_WORK"):
        curve.autoscale(axis="y")
    curve.set_ylabel("Training MSE")
    S.clean(curve)
    for j, axis in enumerate(axs[i]):
        axis.text(
            -0.1,
            1.065,
            chr(65 + 2 * i + j)
            + ("   " + ["Coefficient", "Function"][i] if j == 0 else ""),
            transform=axis.transAxes,
            fontsize=21,
        )
axs[1, 0].set_xlabel(r"Candidates $N$")
axs[1, 1].set_xlabel(r"GD updates $k$")
save(fig, "sg_candidates")
fig, axs = plt.subplots(
    4, 2, figsize=(14, 14.6), sharex=True, sharey=True, squeeze=False
)
fig.subplots_adjust(
    top=0.89, left=0.092, right=0.978, bottom=0.065, hspace=0.24, wspace=0.14
)
legend(lines, 0.5, 3, 20)
for i, (op, k) in enumerate([("GD", 50), ("GD", 200), ("Adam", 50), ("Adam", 200)]):
    for j, fac in enumerate(factors[:2]):
        ax = axs[i, j]
        acc(ax, op, k, fac)
        assert len(ax.lines[0].get_xdata()) == 11
        if j == 0:
            ax.set_ylabel(f"{op}, {k}\nAccuracy (%)", fontsize=19)
        if i == 0:
            ax.set_title(
                ["Coefficient", "Function"][j], fontsize=22, fontweight="bold", pad=12
            )
        if i == 3:
            ax.set_xlabel(r"Candidates $N$", fontsize=19)
save(fig, "sg_sweep_all")
