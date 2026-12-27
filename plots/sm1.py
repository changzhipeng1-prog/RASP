"""GD-only prediction comparison; recorded curves and measured Jacobian drift snapshots.
Cases are illustrative coefficient pairs from fitting and Bratu pools. Lines connect the saved diagnostic snapshots.
"""

from pathlib import Path
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import paper_style as S

B = Path(os.environ.get("RASP_WORK", Path(__file__).resolve().parents[1]))
f = B / "data/diagnostics/natural_counterexamples.json"
p = json.loads(f.read_text())["pools"]

snapshots = json.loads((B / "data/gd_selected_jacobian_snapshots.json").read_text())
failure = json.loads(
    (B / "data/gd_bratu_coefficient_prediction_failure.json").read_text()
)
key2 = "GD-source_coefficient-bratu-failure"
p[key2] = {"curves": {}, "drift_200": {}}
for t, c in zip(["lower_s0", "higher_s0"], failure["candidates"]):
    p[key2][t] = c["tag"]
    p[key2]["curves"][t] = c["actual"]
    p[key2]["curves"]["pred_" + t] = c["prediction"]
    p[key2]["drift_200"][t] = c["snapshots"][-1]["drift_J"]
    snapshots[c["tag"]] = {"snapshots": c["snapshots"]}
    assert np.isclose(c["prediction"][0], c["actual"][0])
keys = ["GD-source_coefficient-function_fitting", key2]
colors = [S.COLORS["spectrum"], S.COLORS["intuition"]]
S.apply()
fig = plt.figure(figsize=(16, 10.5))
top = fig.add_gridspec(
    2, 2, left=0.09, right=0.98, bottom=0.105, top=0.95, wspace=0.30, hspace=0.42
)
axs = np.array([[fig.add_subplot(top[i, j]) for j in range(2)] for i in range(2)])
for j, key in enumerate(keys):
    v = p[key]
    labs = (
        [r"$\rho=0.70$", r"$\rho=1.50$"] if j == 0 else [r"$\rho=1.50$", r"$\rho=0.50$"]
    )
    for i, t in enumerate(["lower_s0", "higher_s0"]):
        for prefix, style, lw in [("", "-", 2.8), ("pred_", ":", 5.5)]:
            y = v["curves"][prefix + t]
            axs[0, j].plot(
                range(len(y)),
                y,
                color=colors[i],
                ls=style,
                lw=lw,
                dash_capstyle="round",
            )
        z = v["drift_200"][t]
        recorded = snapshots[v[t]]["snapshots"]
        assert np.isclose(recorded[-1]["drift_J"], z)
        axs[1, j].plot(
            [a["k"] for a in recorded],
            [a["drift_J"] for a in recorded],
            color=colors[i],
            lw=3.5,
            ls="-" if i == 0 else "--",
            label=labs[i],
        )
    axs[0, j].set(
        xlim=(0, 200),
        yscale="log",
        xlabel="GD updates $k$",
        ylabel=r"$\mathrm{MSE}_n(\theta_k),\ S(t)$",
    )
    handles = [Line2D([], [], color=c, lw=3, label=l) for c, l in zip(colors, labs)]
    handles += [
        Line2D([], [], color="#444444", lw=2.8, label="Actual GD"),
        Line2D(
            [],
            [],
            color="#444444",
            lw=5.5,
            ls=":",
            dash_capstyle="round",
            label=r"$S(t)$",
        ),
    ]
    axs[0, j].legend(
        handles=handles, fontsize=15, frameon=False, loc="upper right", ncol=2
    )
    axs[1, j].set(
        xlim=(0, 200),
        ylim=(0, 0.24),
        xlabel="GD updates $k$",
        ylabel=r"$\|J_k-J_0\|_F/\|J_0\|_F$",
    )
    axs[1, j].legend(
        frameon=False, fontsize=15, loc="upper left" if j == 0 else "lower right"
    )
axs[0, 0].set_ylim(0.009, 0.25)
axs[0, 1].set_ylim(0.0006, 0.25)
for ax, letter in zip(axs.flat, "ABCD"):
    if os.getenv("RASP_WORK"):
        ax.autoscale(axis="y")
    S.clean(ax)
    ax.text(-0.15, 1.04, letter, transform=ax.transAxes, fontsize=25, fontweight="bold")


S.save(fig, B / "outputs/gd_jacobian_pairs")
fig = plt.figure(figsize=(16, 7.5))
