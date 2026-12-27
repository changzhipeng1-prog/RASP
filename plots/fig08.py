import math, csv, json, itertools, collections, statistics as st
from pathlib import Path
import os
from matplotlib.patches import Wedge
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

p = Path(os.environ.get("RASP_WORK", Path(__file__).resolve().parents[1])) / "data"
out = p.parent / "outputs"
out.mkdir(exist_ok=True)
ids = {
    r["tag"]: f"{r['checkpoint_index']:04d}"
    for r in json.load(open(p / "sine_gordon.json"))["records"]
}
rows = [r for r in csv.DictReader(open(p / "sg_scores.csv")) if r["k"] == "200"]
methods = ["distance", "s0", "RASP", "test"]
ref = (
    {}
    if os.getenv("RASP_WORK")
    else {
        (int(r["N"]), r["rule"]): r
        for r in csv.DictReader(open(p / "sg_selection.csv"))
        if r["k"] == "200"
    }
)
summary = []
acc = {}
pairs = [collections.Counter(), collections.Counter()]
with open(out / "sg_choices_200.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        ["seed", "N", "candidate_ids"]
        + [k + "_id" for k in methods]
        + [k + "_test_pct" for k in methods]
    )
    for n in range(2, 13):
        errors = []
        hits = []
        train_hits = []
        both = []
        for seed in range(3):
            for sub in itertools.combinations(
                [r for r in rows if int(r["seed"]) == seed], n
            ):
                chosen = [
                    [r for r in sub if float(r[k]) == min(float(q[k]) for q in sub)]
                    for k in methods
                ]
                err = [
                    st.mean(float(r["test"]) * 100 for r in winners)
                    for winners in chosen
                ]
                errors.append(err)
                hits.append(
                    [st.mean(r in chosen[3] for r in winners) for winners in chosen]
                )
                minimum = min(float(v["train"]) for v in sub)
                train_hits.append(
                    st.mean(float(r["train"]) == minimum for r in chosen[2])
                )
                both.append(
                    st.mean(
                        float(r["train"]) == minimum and r in chosen[3]
                        for r in chosen[2]
                    )
                )
                label = lambda L: " / ".join(ids[r["tag"]] for r in L)
                w.writerow([seed, n, label(sub), *map(label, chosen), *err])
                if n == 4:
                    for j in range(2):
                        for category, weight in enumerate(
                            [both[-1], hits[-1][2] - both[-1], 1 - hits[-1][2]]
                        ):
                            if weight > 0:
                                pairs[j][err[j], err[2], category] += weight
        for j, k in enumerate(methods):
            acc[n, k] = 100 * st.mean(r[j] for r in hits)
            if n > 4 or os.getenv("RASP_WORK"):
                continue
            assert abs(acc[n, k] - float(ref[n, k]["test_accuracy"])) < 1e-7
            assert (
                abs(st.mean(r[j] for r in errors) - float(ref[n, k]["test_percent"]))
                < 1e-7
            )
        assert len(errors) == 3 * math.comb(12, n)
        summary.append(
            [
                n,
                len(errors),
                sum(train_hits),
                sum(both),
                sum(r[2] for r in hits),
                *[acc[n, k] for k in methods[:3]],
                *[st.mean(r[j] for r in errors) for j in range(4)],
            ]
        )
with (out / "sg_test_sizes_200.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "N",
            "subsets",
            "train_best",
            "both_best",
            "test_best",
            "proximity_accuracy_pct",
            "s0_accuracy_pct",
            "rasp_accuracy_pct",
            "proximity_mean_pct",
            "s0_mean_pct",
            "rasp_mean_pct",
            "oracle_mean_pct",
        ]
    )
    w.writerows(summary)
for c in pairs:
    print(
        "Multiple categories at same location:",
        len(c) - len(set((x, y) for x, y, k in c)),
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
palette = ["#275487", "#DC9126", "#A2A6AF"]
for j, ax in enumerate(axs[1:]):
    hi = max(0.64, 1.1 * max(max(x, y) for x, y, _ in pairs[j]))
    ax.set(
        xlim=(0, hi),
        ylim=(0, hi),
        xticks=[0, 0.2, 0.4, 0.6],
        yticks=[0, 0.2, 0.4, 0.6],
        xlabel=names[j],
        ylabel="RASP",
    )
    ax.set_aspect("equal")
    ax.plot([0, hi], [0, hi], ls="--", color="#86868a", lw=1.8, zorder=1)
    grouped = collections.defaultdict(collections.Counter)
    for (x, y, category), v in pairs[j].items():
        grouped[x, y][category] += v
    assert math.isclose(sum(sum(cnt.values()) for cnt in grouped.values()), 1485)
    for (x, y), cnt in sorted(grouped.items(), key=lambda t: -sum(t[1].values())):
        count = sum(cnt.values())
        angle = 90.0
        for cat in sorted(cnt):
            end = angle + 360 * cnt[cat] / count
            ax.add_patch(
                Wedge(
                    (x, y),
                    0.0075 * count**0.32,
                    angle,
                    end,
                    facecolor=palette[cat],
                    edgecolor="white",
                    linewidth=0.32,
                    zorder=2,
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
        for c, l in zip(palette, ["Best on both", "Best on test only", "Other"])
    ],
    loc="upper center",
    bbox_to_anchor=(0.68, 1.005),
    ncol=3,
    frameon=False,
    handletextpad=0.3,
)
for ext in ["pdf", "png"]:
    fig.savefig(
        out / ("sg_test_selection." + ext),
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.08,
    )
