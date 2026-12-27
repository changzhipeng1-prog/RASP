"""Figure 9. DeepONet coefficient transfer, all seeds and test sets."""

from results import d, res, points, ops, np, it

import os
import paper_style as S
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter

S.apply()
plt.rcParams.update({"mathtext.default": "bf", "axes.linewidth": 2.1})
out = d
methods = ["intuition", "s0", "spectrum"]
labels = ["Proximity", r"$s_0$", "RASP"]
styles = [
    dict(
        color=S.COLORS[m],
        ls=S.STYLES[m],
        lw=3.1,
        marker=marker,
        ms=ms,
        mfc=fc,
        mew=2.4,
        clip_on=False,
    )
    for m, marker, ms, fc in zip(
        methods,
        ["s", "^", "o"],
        [12, 8, 10],
        ["white", S.COLORS["s0"], S.COLORS["spectrum"]],
    )
]
lines = [Line2D([], [], **sty, label=lab) for sty, lab in zip(styles, labels)]
equations = {"E": ("Elliptic", "#3C5488"), "H": ("Heat", "#B58A42")}
dots = [
    Line2D([], [], ls="", marker="o", ms=11, color=c, label=l)
    for l, c in equations.values()
]


def accuracy(a, o):
    for i, (p, (label, _)) in enumerate(equations.items()):
        x = np.array([0, 1]) + 2 * i
        for m, sty in enumerate(styles):
            y = [100 * res[p, o, k, 4][m, 0] for k in (50, 200)]
            a.plot(x, y, **sty, zorder=3 + m)
        a.text(
            x.mean(),
            -0.19,
            label,
            ha="center",
            va="top",
            transform=a.get_xaxis_transform(),
            fontsize=17,
        )
    a.set(xlim=(-0.32, 3.32), xticks=range(4), xticklabels=["50", "200"] * 2)
    if o == "GD":
        a.set(ylim=(66, 104), yticks=[70, 80, 90, 100])
    else:
        a.set(ylim=(0, 85), yticks=[0, 20, 40, 60, 80])
    if os.getenv("RASP_WORK"):
        a.set_ylim(-2, 104)
    a.axvline(1.5, color="#c4c9ce", lw=1.4, zorder=0)
    a.set_ylabel("Accuracy (%)", fontsize=17)
    a.tick_params(labelsize=16)
    S.clean(a)


def scatter(a, o, j):
    low, high, ticks = (
        (1.9, 21, [2, 5, 10, 20]) if o == "GD" else (1.55, 16, [2, 5, 10, 15])
    )
    if os.getenv("RASP_WORK"):
        vals = (
            np.concatenate(
                [
                    v[:, [j, 2], 3].ravel()
                    for (p, opt, k, n), v in points.items()
                    if opt == o
                ]
            )
            * 100
        )
        low = min(low, vals.min() * 0.9)
        high = max(high, vals.max() * 1.1)
    a.plot([low, high], [low, high], ls="--", color="#777777", lw=2, zorder=0)
    for p, (_, c) in equations.items():
        xy = 100 * np.vstack(
            [
                points[p, o, k, n][:, [j, 2], 3]
                for k, n in it.product([50, 200], [2, 3, 4])
            ]
        )
        assert (
            len(xy) == 3 * 2 * (66 + 220 + 495) and xy.min() > low and xy.max() < high
        )
        pair, cnt = np.unique(xy, axis=0, return_counts=True)
        ix = np.argsort(-cnt)
        a.scatter(
            *pair[ix].T, s=19 + cnt[ix] * 2.1, color=c, alpha=0.54, edgecolors="none"
        )
    a.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high))
    for axis in [a.xaxis, a.yaxis]:
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FormatStrFormatter("%d"))
        axis.set_minor_locator(FixedLocator([]))
    a.set_xlabel(labels[j], fontsize=17)
    a.set_ylabel("RASP", fontsize=17)
    a.tick_params(labelsize=16)
    S.clean(a)


fig = plt.figure(figsize=(16, 10.2))
for i, o in enumerate(ops):
    y = 0.565 - 0.45 * i
    for j, (x, w) in enumerate([(0.071, 0.256), (0.412, 0.233), (0.731, 0.233)]):
        a = fig.add_axes([x, y, w, 0.305])
        if j == 0:
            accuracy(a, o)
        else:
            scatter(a, o, j - 1)
        fig.text(
            x - 0.042,
            y + 0.326,
            chr(65 + 3 * i + j) + ("   " + o if j == 0 else ""),
            fontsize=21,
        )
fig.legend(
    handles=lines,
    loc="upper center",
    bbox_to_anchor=(0.29, 1.012),
    ncol=3,
    frameon=False,
    fontsize=18,
    handlelength=2.5,
    columnspacing=1.4,
    handletextpad=0.55,
)
fig.legend(
    handles=dots,
    loc="upper center",
    bbox_to_anchor=(0.73, 1.012),
    ncol=2,
    frameon=False,
    fontsize=18,
    handlelength=1,
    columnspacing=1.4,
    handletextpad=0.35,
)
fig.savefig(d / "deeponet_coefficients.png", dpi=120, bbox_inches="tight")
S.save(fig, out / "deeponet_coefficients")
