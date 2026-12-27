"""Figure 2: constructed pair (A,B) and pretrained pair with a GD control (C,D)."""

from pathlib import Path
import os
import json
import numpy as np
import paper_style as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

B = Path(os.environ.get("RASP_WORK", Path(__file__).resolve().parents[1]))
p = json.loads((B / "data/constructed.json").read_text())
t = next(x for x in p if x["testbed"] == "ff")
p = next(x for x in t["pairs"] if x["kind"] == "single" and x["ratio"] == 5)
q = json.loads((B / "data/diagnostics/natural_counterexamples.json").read_text())[
    "pools"
]["GD-source_coefficient-function_fitting"]
S.apply()
plt.rcParams.update(
    {
        "font.size": 16,
        "axes.labelsize": 19,
        "xtick.labelsize": 15,
        "ytick.labelsize": 16,
    }
)
fig, axs = plt.subplots(2, 2, figsize=(15, 10.5))
colors = [S.COLORS["spectrum"], S.COLORS["intuition"]]
vals = []
for name in ["A", "B"]:
    r = p[name]
    slow = r["energy_frac_slow_K0"]
    fast = r["energy_frac_fast_K0"]
    vals.append(np.array([slow, 1 - slow - fast, fast]) * r["mse_actual"][0])
nat = []
for key in ["lower_s0", "higher_s0"]:
    c = q["cumulative_energy"][key]["k0"]["same_time_K"]
    e = np.array([c["0.001"], c["0.01"], c["0.1"], c["total_half_sse"]])
    nat.append(np.diff(np.r_[0, e]) * 2 / t["n"])


def sci(x):
    a, b = f"{x:.3e}".split("e")
    return a + r"\times10^{" + str(int(b)) + "}"


for j, (data, labels, names) in enumerate(
    [
        (
            vals,
            [r"$[0,10^{-3}]$", r"$(10^{-3},0.03)$", r"$[0.03,1]$"],
            [
                r"$S_A(0)=" + sci(sum(vals[0])) + "$",
                r"$S_B(0)=" + sci(sum(vals[1])) + "$",
            ],
        ),
        (
            nat,
            [
                r"$[0,10^{-3}]$",
                r"$(10^{-3},10^{-2}]$",
                r"$(10^{-2},10^{-1}]$",
                r"$(10^{-1},1]$",
            ],
            [
                r"$\rho=0.70,\quad S(0)=" + sci(sum(nat[0])) + "$",
                r"$\rho=1.50,\quad S(0)=" + sci(sum(nat[1])) + "$",
            ],
        ),
    ]
):
    ax = axs[j, 0]
    x = np.arange(len(labels))
    w = 0.34
    for i, (v, c, label) in enumerate(zip(data, colors, names)):
        ax.bar(x + (i - 0.5) * w, v, width=w, color=c, label=label)
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel(r"$\lambda_i/\lambda_{\max}$")
    ax.set_ylabel(r"$\frac{1}{n}\sum_{i\in I}c_i^2$")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.set_ylim(0, max(max(v) for v in data) * 1.40)
    ax.legend(frameon=False, fontsize=13, loc="upper left")
    S.clean(ax)
for i, name in enumerate(["A", "B"]):
    for k, style, lw in [("mse_actual", "-", 2.7), ("mse_pred_K0", ":", 5.4)]:
        y = p[name][k]
        axs[0, 1].plot(
            np.arange(len(y)),
            y,
            color=colors[i],
            ls=style,
            lw=lw,
            dash_capstyle="round",
        )
for i, key in enumerate(["lower_s0", "higher_s0"]):
    for prefix, style, lw in [("", "-", 2.7), ("pred_", ":", 5.4)]:
        y = q["curves"][prefix + key]
        axs[1, 1].plot(
            np.arange(len(y)),
            y,
            color=colors[i],
            ls=style,
            lw=lw,
            dash_capstyle="round",
        )
control = json.loads((B / "data/random_gd_control.json").read_text())
assert (
    control["seed"] == q["seed"] == 0
    and len(control["mse"]) == len(q["curves"]["higher_s0"]) == 201
)
axs[1, 1].plot(range(201), control["mse"], ls="--", color="black", lw=2.7)
for j in range(2):
    ax = axs[j, 1]
    ax.set(
        yscale="log",
        xlim=(0, [60, 200][j]),
        xlabel="GD updates $k$",
        ylabel=r"$\mathrm{MSE}_n(\theta_k),\ S(t)$",
    )
    S.clean(ax)
    handles = [
        Line2D([], [], color="#444444", lw=2.7, label="GD"),
        Line2D(
            [], [], color="#444444", lw=5.4, ls=":", dash_capstyle="round", label="RASP"
        ),
    ]
    if j:
        handles.append(
            Line2D([], [], color="black", lw=2.7, ls="--", label="Random init.")
        )
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=14,
        loc="upper right",
        ncol=len(handles),
        handlelength=2,
        columnspacing=1.1,
        handletextpad=0.5,
    )
if not os.getenv("RASP_WORK"):
    axs[0, 1].set_ylim(8e-5, 3e-3)
    axs[1, 1].set_ylim(0.009, 2.5)
for ax, letter in zip(axs.flat, "ABCD"):
    ax.text(-0.13, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=23)
fig.subplots_adjust(
    left=0.09, right=0.98, top=0.92, bottom=0.12, wspace=0.30, hspace=0.40
)
S.save(fig, B / ("outputs/residual_energy"))
for i in range(2):
    assert np.isclose(sum(vals[i]), p[["A", "B"][i]]["mse_actual"][0])
    assert np.isclose(sum(nat[i]), q["mse0"][i])
