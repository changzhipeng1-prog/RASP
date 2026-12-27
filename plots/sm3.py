from results import d, res

import paper_style as S
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

S.apply()
plt.rcParams.update({"mathtext.default": "bf", "axes.linewidth": 2.1})
out = d


def save(fig, name):
    fig.savefig(d / f"{name}.png", dpi=120, bbox_inches="tight")
    S.save(fig, out / name)


clr = ["#3C5488", "#B58A42", "#A64B70"]
styles = [
    dict(color=S.COLORS[m], ls=S.STYLES[m], lw=3.5)
    for m in ["intuition", "s0", "spectrum"]
]
lines = [
    Line2D([], [], **sty, label=lab)
    for sty, lab in zip(styles, ["Proximity / widest", r"$s_0$", "RASP"])
]
fig, axs = plt.subplots(1, 2, figsize=(15, 4.4))
for i, (a, k) in enumerate(zip(axs, [50, 200])):
    for m, sty in zip(
        [0, 1, 4, 2], styles[:2] + [dict(lw=3.5, color="#248486", ls=":")] + styles[2:]
    ):
        a.plot(
            [2, 3, 4],
            [100 * res["H", "Adam", k, n][m, 0] for n in [2, 3, 4]],
            **sty,
            marker="o",
            ms=8,
        )
    a.set(xticks=[2, 3, 4], ylim=(0, 105), yticks=[0, 25, 50, 75, 100])
    a.set_xlabel("Candidates $N$", fontsize=18)
    a.set_ylabel("Accuracy (%)", fontsize=18)
    a.set_title(f"{chr(65 + i)}   {k} updates", loc="left", fontsize=19)
    S.clean(a)
fig.legend(
    handles=[
        Line2D([], [], **styles[0], label="Proximity"),
        lines[1],
        Line2D([], [], color="#248486", lw=3.5, ls=":", label="Unpreconditioned"),
        lines[2],
    ],
    ncol=4,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.13),
    frameon=False,
    fontsize=18,
)
fig.subplots_adjust(top=0.8, wspace=0.32)
save(fig, "heat_control_unified")
