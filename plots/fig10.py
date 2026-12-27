from results import d, get, methods, test, it, np, csv, res
from matplotlib.patches import Wedge
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import collections, math

out = d
out.mkdir(exist_ok=True)
summary = []
acc = {}
pairs = [collections.Counter(), collections.Counter()]
for n in range(2, 13):
    ix = np.array(list(it.combinations(range(12), n)))
    records = []
    joint = 0.0
    for seed in range(3):
        g = get("E", "GD", 200, seed)
        pred = np.stack([g[m][ix] for m in methods], 2)
        w = pred == pred.min(1, keepdims=True)
        w = w / w.sum(1, keepdims=True)
        train = g["mse"][ix]
        trained = train == train.min(1, keepdims=True)
        for t in test:
            v = g[t][ix] * 100
            best = v.min(1, keepdims=True)
            hits = (w * (v == best)[:, :, None]).sum(1)
            err = (w * v[:, :, None]).sum(1)
            records.append(np.hstack([hits, err, best]))
            both = (w[:, :, 2] * trained * (v == best)).sum(1)
            joint += both.sum()
            train_hit = (w[:, :, 2] * trained).sum(1)
            if n == 4:
                for j in range(2):
                    for (x, y), h, b, tr in zip(
                        err[:, [j, 2]], hits[:, 2], both, train_hit
                    ):
                        for cat, weight in enumerate(
                            (b, tr - b, h - b, 1 - tr - h + b)
                        ):
                            if weight > 0:
                                pairs[j][x, y, cat] += weight
    z = np.vstack(records)
    assert len(z) == 9 * math.comb(12, n)
    if n <= 4:
        np.testing.assert_allclose(
            z.mean(0)[:6],
            res["E", "GD", 200, n][:3, 2:].T.ravel()
            * 100
            / np.array([100] * 3 + [1] * 3),
        )
    for j, k in enumerate(methods):
        acc[n, k] = 100 * z[:, j].mean()
    summary.append([n, len(z), joint, *z.mean(0)])
with open(out / "elliptic_gd_selection.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "N",
            "evaluations",
            "both_best",
            "proximity_acc",
            "s0_acc",
            "rasp_acc",
            "proximity_error_pct",
            "s0_error_pct",
            "rasp_error_pct",
            "best_error_pct",
        ]
    )
    w.writerows(summary)
print(
    [
        (min(x for x, y, c in a), max(x for x, y, c in a), max(y for x, y, c in a))
        for a in pairs
    ]
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 16,
        "axes.labelsize": 18,
        "axes.labelweight": "bold",
        "font.weight": "bold",
        "mathtext.default": "bf",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.7,
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "pdf.fonttype": 42,
    }
)
fig, axs = plt.subplots(1, 3, figsize=(16, 5.55))
fig.subplots_adjust(left=0.069, right=0.986, bottom=0.18, top=0.79, wspace=0.37)
colors = ["#B58A42", "#8C86A8", "#3C5488"]
names = ["Proximity", r"$s_0$", "RASP"]
a = axs[0]
for j, k in enumerate(methods[:3]):
    xx = list(range(2, 13))
    a.plot(
        xx,
        [acc[n, k] for n in xx],
        color=colors[j],
        ls=["--", "-.", "-"][j],
        lw=3.5,
        marker=["^", "s", "o"][j],
        ms=8,
        label=names[j],
    )
a.set(
    xticks=xx,
    xlim=(1.65, 12.35),
    ylim=(-4, 105),
    yticks=[0, 25, 50, 75, 100],
    xlabel=r"Candidates $N$",
    ylabel="Selection accuracy (%)",
)
a.tick_params(axis="x", labelsize=13)
palette = ["#275487", "#D58B23", "#399581", "#A2A6AF"]
for j, ax in enumerate(axs[1:]):
    hi = [10.6, 12.5][j]
    lo = min(1, 0.95 * min(min(x, y) for x, y, c in pairs[j]))
    hi = max(hi, 1.02 * max(max(x, y) for x, y, c in pairs[j]))
    ax.set(
        xlim=(lo, hi),
        ylim=(lo, hi),
        xticks=np.arange(2, hi, 2),
        yticks=np.arange(2, hi, 2),
        xlabel=names[j],
        ylabel="RASP",
    )
    ax.set_aspect("equal")
    ax.plot([lo, hi], [lo, hi], ls="--", color="#86868a", lw=1.8, zorder=1)
    grouped = collections.defaultdict(collections.Counter)
    for (x, y, category), v in pairs[j].items():
        grouped[x, y][category] += v
    assert np.isclose(sum(sum(cnt.values()) for cnt in grouped.values()), 4455)
    for (x, y), cnt in sorted(grouped.items(), key=lambda t: -sum(t[1].values())):
        count = sum(cnt.values())
        angle = 90.0
        for cat in sorted(cnt):
            end = angle + 360 * cnt[cat] / count
            ax.add_patch(
                Wedge(
                    (x, y),
                    0.102 * count**0.29,
                    angle,
                    end,
                    facecolor=palette[cat],
                    edgecolor="white",
                    linewidth=0.32,
                    zorder=2 + cat,
                )
            )
            angle = end
for l, ax in zip("ABC", axs):
    ax.text(-0.21, 1.09, l, transform=ax.transAxes, fontsize=23)
fig.legend(
    *a.get_legend_handles_labels(),
    loc="upper center",
    bbox_to_anchor=(0.2, 1.005),
    frameon=False,
    ncol=3,
    handlelength=2,
    handletextpad=0.5,
    columnspacing=1.1,
)
fig.legend(
    handles=[
        Line2D([], [], marker="o", ls="", ms=10, color=c, label=l)
        for i, (c, l) in enumerate(
            zip(
                palette,
                [
                    "Best on both",
                    "Best on training only",
                    "Best on test only",
                    "Neither",
                ],
            )
        )
        if any(cat == i for p in pairs for x, y, cat in p)
    ],
    loc="upper center",
    bbox_to_anchor=(0.68, 1.005),
    ncol=3,
    frameon=False,
    handletextpad=0.3,
)
for ext in ["pdf", "png"]:
    fig.savefig(
        out / ("elliptic_gd_selection." + ext),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.08,
    )
