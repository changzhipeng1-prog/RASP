from pathlib import Path
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import DrawingArea, AnnotationBbox
from matplotlib.patches import Circle, Polygon
import paper_style as S

B = Path(os.environ.get("RASP_WORK", Path(__file__).resolve().parents[1]))
base = B / "outputs"
S.apply()

fig = plt.figure(figsize=(16, 6.9))
deviation = json.loads((B / "data/diagnostics/fullpool_deviation.json").read_text())
selection = json.loads((B / "data/diagnostics/recompute.json").read_text())
rows = []
counts = []
for factor, short in [
    ("source_coefficient", "Coeff."),
    ("source_function", "Function"),
    ("network_width", "Width"),
]:
    for task, name in [
        ("function_fitting", "Fitting"),
        ("sine_gordon", "Sine–Gordon"),
        ("cubic_helmholtz", "Cubic Helmholtz"),
        ("bratu", "Bratu"),
    ]:
        if factor == "network_width" and task not in (
            "function_fitting",
            "sine_gordon",
        ):
            continue
        key = f"GD-{factor}-{task}"
        v = {}
        for k in [50, 200]:
            dev = deviation[key][f"k{k}"]["abs_log10_dev"]
            sel = selection[key][f"k{k}/N2"]
            sizes = [int((1 + np.sqrt(1 + 8 * n)) / 2) for n in sel["subsets_per_seed"]]
            assert sum(sizes) == dev["n"]
            assert all(
                n * (n - 1) // 2 == pairs
                for n, pairs in zip(sizes, sel["subsets_per_seed"])
            )
            v[str(k)] = {
                "median_error": dev["median"],
                "accuracy": sel["methods"]["spectrum"]["strict_accuracy"],
                "s0_accuracy": sel["methods"]["s0"]["strict_accuracy"],
            }
        counts.append(
            {
                "pool": key,
                "candidates": dev["n"],
                "pairs_per_budget": sum(sel["subsets_per_seed"]),
            }
        )
        rows.append((short + " / " + name, v))
assert len(rows) == 10
assert sum(x["candidates"] for x in counts) == 348
assert sum(x["pairs_per_budget"] for x in counts) == 1734
(base / "gd_pool_errors_sources.json").write_text(
    json.dumps(
        {
            "aggregate_sources": [
                "data/diagnostics/fullpool_deviation.json",
                "data/diagnostics/recompute.json",
            ],
            "coverage": counts,
            "budgets": [50, 200],
            "selection": "All same-seed pairs; uniform score ties, equal seed weights; pools remain separate.",
        },
        indent=2,
    )
    + "\n"
)

bottom = fig.add_gridspec(
    1, 2, left=0.29, right=0.98, bottom=0.235, top=0.93, wspace=0.18
)
axs = [fig.add_subplot(bottom[0, 0]), fig.add_subplot(bottom[0, 1])]
colors = [S.COLORS["spectrum"], S.COLORS["intuition"]]
for j, metric in enumerate(["median_error", "accuracy"]):
    ax = axs[j]
    for i, (label, v) in enumerate(rows):
        for method, offset, color in (
            [("accuracy", 0, S.COLORS["spectrum"]), ("s0_accuracy", 0, "#C73535")]
            if j
            else [("median_error", 0, S.COLORS["spectrum"])]
        ):
            values = [
                100 * (1 - v[str(k)][method]) if j else v[str(k)][method]
                for k in [50, 200]
            ]
            dashed = method == "s0_accuracy"
            ax.plot(
                values,
                [i, i],
                color=color,
                lw=1.5,
                ls="--" if dashed else "-",
                alpha=0.8,
                zorder=1,
            )
            if dashed:
                for idx, x in enumerate(values):
                    area = DrawingArea(12, 12, 0, 0)
                    kw = dict(
                        edgecolor=color,
                        facecolor="none",
                        linewidth=1.6,
                        linestyle=(0, (1.5, 1.3)),
                    )
                    patch = (
                        Circle((6, 6), 4.7, **kw)
                        if idx == 0
                        else Polygon(
                            [(6, 11), (11, 6), (6, 1), (1, 6)], closed=True, **kw
                        )
                    )
                    area.add_artist(patch)
                    ax.add_artist(
                        AnnotationBbox(area, (x, i), frameon=False, pad=0, zorder=5)
                    )
            else:
                ax.scatter(
                    values[0],
                    i,
                    s=65,
                    facecolors="white",
                    edgecolors=color,
                    linewidths=1.8,
                    zorder=3,
                )
                ax.scatter(values[1], i, s=60, color=color, marker="D", zorder=4)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=14)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlabel(
        "Median prediction error (dex)" if j == 0 else "Pairwise selection error (%)",
        fontsize=20,
    )
    if j == 0:
        ax.set_xlim(
            -0.025,
            max(v[str(k)]["median_error"] for _, v in rows for k in [50, 200]) * 1.12,
        )
    else:
        ax.set_xlim(-2, 102 if os.getenv("RASP_WORK") else 70)
        ax.set_xticks([0, 20, 40, 60, 70])
    if j == 1:
        ax.tick_params(axis="y", labelleft=False)
    S.clean(ax)
    ax.text(
        -0.05, 1.04, "AB"[j], transform=ax.transAxes, fontsize=25, fontweight="bold"
    )
fig.legend(
    handles=[
        Line2D([], [], color=S.COLORS["spectrum"], lw=3, label="RASP"),
        Line2D([], [], color="#C73535", lw=3, ls="--", label=r"$s_0$"),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            mfc="white",
            mec="#444444",
            mew=2,
            markersize=8,
            label="50 updates",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="D",
            color="#444444",
            markersize=8,
            label="200 updates",
        ),
    ],
    loc="lower center",
    bbox_to_anchor=(0.61, 0.002),
    ncol=4,
    frameon=False,
    fontsize=15,
)

S.save(fig, base / "gd_pool_errors")
