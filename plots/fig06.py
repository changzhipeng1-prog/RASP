"""Main paper: four-way accuracy and full paired MSE for SG, DeepONet at k=200."""

from pathlib import Path
import os
import json, csv
import numpy as np
import paper_style as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

B = Path(os.environ.get("RASP_WORK", Path(__file__).resolve().parents[1]))
out = B / "outputs"
S.apply()
plt.rcParams.update({"mathtext.default": "bf", "axes.linewidth": 2.0})
methods = ["intuition", "s0", "spectrum"]
labels = ["Proximity / widest", r"$s_0$", "RASP"]
ops = ["GD", "Adam"]
factors = ["source_coefficient", "source_function", "network_width"]
colors = ["#3C5488", "#B58A42", "#A64B70"]
data = json.loads((B / "data/sg_pairs.json").read_text())
stats = json.loads((B / "data/diagnostics/recompute.json").read_text())
rows = list(csv.DictReader((B / "data/settings.csv").open()))


def accuracy(task, op, pool, k, m):
    ref = stats[f"{op}-{pool}-{task}"][f"k{k}/N4"]["methods"][m]["strict_accuracy"]
    (r,) = [
        x
        for x in rows
        if (x["problem"], x["opt"], x["pool"], x["k"], x["N"])
        == (task, op, pool, str(k), "4")
    ]
    assert np.isclose(ref, float(r[m + "_acc"]))
    return 100 * ref


def save(fig, name):
    S.save(fig, out / name)


fig = plt.figure(figsize=(16, 10.2))
theta = np.arange(6) * np.pi / 3
lo, hi = data["axis_limits"]
for i, op in enumerate(ops):
    y = 0.565 - 0.43 * i
    ax = fig.add_axes([0.088, y + 0.021, 0.182, 0.27], projection="polar")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for m in methods:
        v = [
            accuracy("sine_gordon", op, factors[j], k, m)
            for j, k in [(0, 50), (1, 50), (2, 50), (2, 200), (1, 200), (0, 200)]
        ]
        ax.plot(
            np.r_[theta, theta[0]],
            v + [v[0]],
            color=S.COLORS[m],
            ls=S.STYLES[m],
            lw=3.6,
        )
    ax.set_xticks(
        theta,
        [
            "Coeff.\n50",
            "Function\n50",
            "Width\n50",
            "Width\n200",
            "Function\n200",
            "Coeff.\n200",
        ],
    )
    ax.tick_params(axis="x", pad=15, labelsize=16)
    for t, l in zip(theta, ax.get_xticklabels()):
        l.set_ha(
            "left" if np.sin(t) > 0.1 else "right" if np.sin(t) < -0.1 else "center"
        )
    ax.set(ylim=(0, 100), yticks=[])
    ax.grid(False)
    ax.text(np.pi / 2, 107, "100%", va="center", fontsize=14)
    fig.text(0.02, y + 0.324, chr(65 + 3 * i) + "   " + op, fontsize=22)
    for j, m in enumerate(methods[:2]):
        a = fig.add_axes([0.401 + 0.334 * j, y, 0.246, 0.307])
        a.plot([lo, hi], [lo, hi], ls="--", color="#777777", lw=2, zorder=0)
        count = 0
        for fac, c in zip(factors, colors):
            (b,) = [
                b
                for b in data["bubbles"]
                if (b["optimizer"], b["factor"], b["baseline"]) == (op, fac, m)
            ]
            x, z, n = np.array([[p["x"], p["y"], p["count"]] for p in b["points"]]).T
            assert n.sum() == b["observations"]
            count += n.sum()
            order = np.argsort(-n)
            a.scatter(
                x[order],
                z[order],
                s=2 * n[order],
                color=c,
                alpha=0.52,
                edgecolors="none",
                rasterized=True,
            )
        assert count == 9872
        a.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi))
        a.set_xticks([1e-6, 1e-4, 1e-2, 1])
        a.set_yticks([1e-6, 1e-4, 1e-2, 1])
        a.set_xlabel(labels[j], fontsize=19)
        a.set_ylabel("RASP", fontsize=19)
        a.tick_params(labelsize=16)
        S.clean(a)
        a.text(-0.16, 1.05, chr(66 + 3 * i + j), transform=a.transAxes, fontsize=22)
fig.legend(
    handles=[
        Line2D([], [], color=S.COLORS[m], ls=S.STYLES[m], lw=4, label=l)
        for m, l in zip(methods, labels)
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, 1.01),
    ncol=3,
    frameon=False,
    fontsize=20,
    handlelength=3,
)
fig.legend(
    handles=[
        Line2D([], [], ls="", marker="o", ms=11, color=c, label=l)
        for c, l in zip(colors, ["Coefficient", "Function", "Width"])
    ],
    loc="lower center",
    bbox_to_anchor=(0.68, -0.015),
    ncol=3,
    frameon=False,
    fontsize=17,
)
save(fig, "sg_main_selection")
