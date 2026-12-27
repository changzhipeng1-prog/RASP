"""Figure 1. Compare the three published pairs, regardless of their new ranking."""

from pathlib import Path
import os
import json, re
import numpy as np
import matplotlib.pyplot as plt
import paper_style as S

B = Path(os.environ.get("RASP_WORK", Path(__file__).resolve().parents[1]))
E = B / "data"
S.apply()
K = 200
BUDGETS = (50, 100, 200)
MARGIN = 2.0
RAND = E
OPT = "Adam"
CA, CB, CR = (
    S.COLORS["spectrum"],
    S.COLORS["intuition"],
    "#8A8A8A",
)  # pair colours as in the mechanism figure
TASK = "function_fitting"


def pool(task):
    """Return {rho: array(seeds, K+1)} with seeds in increasing order."""
    cands = json.loads((E / "pools.json").read_text())[
        f"{OPT}-source_coefficient-{task}"
    ]["candidates"]
    recs = [
        (
            (
                c["relative_coefficient"]
                if c["relative_coefficient"] is not None
                else float(re.search(r"_rel([0-9.]+)_", c["tag"]).group(1))
            ),
            c["seed"],
            c["curve"],
        )
        for c in cands
    ]
    out = {}
    for rho in sorted({r[0] for r in recs}):
        rows = sorted((r[1], r[2]) for r in recs if r[0] == rho)
        assert [s for s, _ in rows] == [0, 1, 2]
        out[rho] = np.array([c for _, c in rows])[:, : K + 1]
    return out


def random_curve(task):
    recs = sorted(
        json.loads((RAND / f"{task}.json").read_text())["records"],
        key=lambda r: r["seed"],
    )
    assert [r["seed"] for r in recs] == [0, 1, 2]
    return np.array([r["mse"] for r in recs]).mean(0)


curves, rnd = pool(TASK), random_curve(TASK)
pairs = [(0.60, 1.50), (0.70, 1.40), (0.80, 1.30)]
fig, axs = plt.subplots(1, 3, figsize=(16, 5.0), sharey=True)
k = np.arange(K + 1)
panels = []
for idx, (ax, (a, b)) in enumerate(zip(axs, pairs)):
    ma, mb = curves[a].mean(0), curves[b].mean(0)
    ax.plot(k, rnd, color=CR, ls=(0, (1, 1.6)), lw=3.0, label="Random init.")
    ax.plot(k, ma, color=CA, ls="-", lw=4.0, label=rf"$\rho={a:.2f}$")
    ax.plot(k, mb, color=CB, ls=(0, (6, 3)), lw=3.6, label=rf"$\rho={b:.2f}$")
    ax.plot(
        0, ma[0], marker="o", ms=13, color=CA, zorder=6, clip_on=False
    )  # initial losses
    ax.plot(
        0,
        mb[0],
        marker="s",
        ms=12,
        mfc="white",
        mec=CB,
        mew=2.8,
        zorder=6,
        clip_on=False,
    )
    ax.set_yscale("log")
    ax.set_xticks([0, 50, 100, 200])
    S.clean(ax)
    S.panel(ax, chr(65 + idx))
    ax.tick_params(labelsize=17)
    h, l = ax.get_legend_handles_labels()
    ax.legend(
        h[1:] + h[:1] if idx == 0 else h[1:],
        l[1:] + l[:1] if idx == 0 else l[1:],
        frameon=False,
        fontsize=17,
        loc="center right",
        bbox_to_anchor=(1.0, 0.60),
        handlelength=2.2,
        borderaxespad=0.2,
    )
    ax.set_xlabel(r"Target updates $k$", fontsize=20)
axs[0].set_ylabel("Target MSE", fontsize=20)
fig.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.88, wspace=0.12)
S.save(fig, B / "outputs" / "setup_counterexample")
