from pathlib import Path
import os
import numpy as np, csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

P = (
    Path(os.environ.get("RASP_WORK", Path(__file__).resolve().parents[1]))
    / "data/fixed"
)
z = np.load(P / "results.npz")
curves = np.load(P / "early_curves.npz")
stats = list(csv.DictReader((P / "summary.csv").open()))
cross = list(csv.DictReader((P / "crossing_steps.csv").open()))
ms = [8, 16, 32, 64, 128]
colors = ["#777777", "#542078", "#549AC6", "#75B94B", "#E9A53B"]
styles = ["-", "--", "-.", ":", (0, (5, 2, 1, 2))]
# Numerical eigenvalue cutoff for panels D and E. Check against the SVD results.
assert len(ms) == len(stats)
for m, row in zip(ms, stats):
    assert int(row["M"]) == m
    eigenvalues = z[f"M{m}_lambda"]
    positive = eigenvalues[eigenvalues > 1e-12]
    assert positive.size == int(row["rank"]) == m
    np.testing.assert_allclose(
        positive.min(), float(row["lambda_min"]), rtol=1e-8, atol=0
    )
    row.update(rank=positive.size, lambda_min=positive.min())
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 18,
        "axes.labelsize": 21,
        "axes.labelweight": "bold",
        "axes.linewidth": 1.3,
        "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    }
)
fig = plt.figure(figsize=(17, 14.5))
gs = fig.add_gridspec(
    3, 6, left=0.075, right=0.99, bottom=0.08, top=0.92, hspace=0.62, wspace=0.95
)
a = fig.add_subplot(gs[0, :3])
b = fig.add_subplot(gs[0, 3:])
mid = [fig.add_subplot(gs[1, i : i + 2]) for i in [0, 2, 4]]
bot = [fig.add_subplot(gs[2, i : i + 2]) for i in [0, 2, 4]]
for m, c, ls in zip(ms, colors, styles):
    a.plot(
        curves["steps"], curves[f"M{m}_mse"], color=c, ls=ls, lw=3, label=rf"$M={m}$"
    )
for ep in [0.1, 0.01]:
    a.axhline(ep, color="#bbbbbb", lw=1, ls=":", zorder=0)
a.set_yscale("log")
a.set_ylim(0.007, 1)
a.set_xlim(0, 4000)
a.set_xticks([0, 1000, 2000, 3000, 4000])
a.set_xlabel("GD updates")
a.set_ylabel("MSE")
# Inset uses the same data and styles, with a linear MSE axis.
zoom = a.inset_axes([0.39, 0.395, 0.59, 0.56])
for m, c, ls in zip(ms, colors, styles):
    zoom.plot(curves["steps"], curves[f"M{m}_mse"], color=c, ls=ls, lw=2.6)
zoom.axhline(0.01, color="#aaa", lw=1, ls=":", zorder=0)
zoom.set(
    xlim=(250, 1550),
    ylim=(0.0095, 0.017),
    xticks=[300, 900, 1500],
    yticks=[0.010, 0.013, 0.016],
)
zoom.tick_params(labelsize=16, pad=2)
for sp in zoom.spines.values():
    sp.set_color("#777")
    sp.set_linewidth(1)
from matplotlib.patches import Rectangle, ConnectionPatch

a.add_patch(
    Rectangle((250, 0.0095), 1300, 0.0075, fill=False, edgecolor="#888", lw=1.3)
)
for start, end in [((250, 0.017), (0, 0)), ((1550, 0.017), (1, 0))]:
    a.add_artist(
        ConnectionPatch(
            start,
            end,
            coordsA=a.transData,
            coordsB=zoom.transAxes,
            color="#999",
            lw=1.1,
            zorder=0.5,
        )
    )
for label in zoom.get_xticklabels():
    label.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.4))
a.set_position(
    [
        0.075,
        a.get_position().y0,
        a.get_position().width - 0.018,
        a.get_position().height,
    ]
)
for ep, c, ls, mk in zip([0.1, 0.01], ["#333333", "#549AC6"], ["-", "--"], ["o", "s"]):
    vals = [
        int(
            next(
                r["first_step"]
                for r in cross
                if int(r["M"]) == m and float(r["threshold"]) == ep
            )
        )
        for m in ms
    ]
    b.plot(
        ms,
        vals,
        color=c,
        ls=ls,
        marker=mk,
        lw=3,
        label=rf"$\varepsilon=10^{{{int(np.log10(ep))}}}$",
    )
b.set_xscale("log", base=2)
b.set_xticks(ms, ms)
b.set_yscale("log")
b.set_ylim(20, 5000)
b.set_yticks([30, 100, 1000, 3000], [30, 100, 1000, 3000])
b.set_xlabel("Width $M$")
b.set_ylabel("First-crossing steps")
b.legend(frameon=False, loc="center left", fontsize=18)
for ax, key, lab in zip(
    mid,
    ["trace", "rank", "lambda_min"],
    [
        r"Trace $\mathrm{Tr}(K_M)$",
        r"Rank $\mathrm{rank}(K_M)$",
        r"$\lambda_{\min}^{+}(K_M)$",
    ],
):
    vals = [float(r[key]) for r in stats]
    ax.plot(ms, vals, color="#3C5488", marker="o", lw=3, ms=7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms, ms)
    ax.set_xlabel("Width $M$")
    ax.set_ylabel(lab)
mid[0].set_ylim(0, 0.5)
mid[0].set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
mid[1].set_ylim(0, 140)
mid[1].set_yticks([0, 32, 64, 96, 128])
mid[1].text(
    0.05, 0.85, r"$\mathrm{rank}(K_M)=M$", transform=mid[1].transAxes, fontsize=17
)
mid[2].set_yscale("log")
mid[2].set_ylim(1e-12, 1e-6)
mid[2].set_yticks([1e-12, 1e-10, 1e-8, 1e-6])
rows = []
for ax, k in zip(bot, [0, 100, 1000]):
    for m, c, ls in zip(ms[:2], colors[:2], styles[:2]):
        lam = z[f"M{m}_lambda"]
        e = z[f"M{m}_energy0"] * np.exp(2 * k * np.log1p(-lam))
        order = np.argsort(lam)
        la = lam[order]
        en = e[order]
        ts = np.unique(np.r_[1e-8, la[(la >= 1e-8) & (la <= 1e-3)], 1e-3])
        ys = np.array([en[la <= t].sum() for t in ts])
        ax.step(ts, ys, where="post", color=c, ls=ls, lw=3, label=rf"$M={m}$")
        ax.annotate(
            f"{ys[-1] * 1000:.2f}",
            (1e-3, ys[-1]),
            xytext=(-4, 7 if m == 16 else -37),
            textcoords="offset points",
            ha="right",
            fontsize=17,
            color=c,
        )
        rows.append(
            dict(
                M=m,
                k=k,
                energy_le_1e3=ys[-1],
                null_energy=float(z[f"M{m}_floor"]),
                total_MSE=float(z[f"M{m}_floor"]) + float(e.sum()),
            )
        )
    ax.set_xscale("log")
    ax.set_xlim(1e-8, 1e-3)
    ax.set_xticks([1e-8, 1e-6, 1e-4, 1e-3])
    ax.set_ylim(0, 0.0155)
    ax.set_yticks([0, 0.005, 0.010, 0.015])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v * 1000:g}"))
    ax.set_xlabel(r"Eigenvalue threshold $\tau$")
    ax.legend(loc="upper left", frameon=False, fontsize=16)
bot[0].set_ylabel("Cumulative residual energy\n" + r"$(\times 10^{-3})$")
for ax in bot[1:]:
    ax.set_ylabel(r"Energy $(\times 10^{-3})$")
for ax, letter in zip([a, b] + mid + bot, "ABCDEFGH"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.minorticks_off()
    s = f"({letter})" + (
        "  " + rf"$k={[0, 100, 1000][bot.index(ax)]}$" if ax in bot else ""
    )
    ax.text(0, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=22)
fig.legend(
    *a.get_legend_handles_labels(),
    ncol=5,
    loc="upper center",
    frameon=False,
    fontsize=23,
    bbox_to_anchor=(0.53, 0.995),
)
for ext in ["png", "pdf"]:
    fig.savefig(
        P.parents[1] / "outputs" / f"width_fixed_feature.{ext}",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.08,
    )
with (P.parents[1] / "outputs/slow_energy.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
print(rows)
