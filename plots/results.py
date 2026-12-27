from pathlib import Path
import os
import numpy as np, csv, itertools as it

d = Path(os.environ.get("RASP_WORK", Path(__file__).resolve().parents[1])) / "outputs"
test = ["test62410", "test62411", "test62412"]
ops = ["GD", "Adam"]
pools = ["E", "H"]
methods = ["prior", "s0", "score"]
data = [
    {k: v if k in ["opt", "pool"] else float(v) for k, v in a.items()}
    for a in csv.DictReader(open(d.parent / "data/operators.csv"))
]


def get(p, o, k, s):
    g = sorted(
        [a for a in data if (a["pool"], a["opt"], a["k"], a["seed"]) == (p, o, k, s)],
        key=lambda a: a["v"],
    )
    assert len(g) == 12
    return {k: np.array([a[k] for a in g]) for k in g[0] if k not in ["pool", "opt"]}


res = {}
points = {}
pairs = []
for p, o, k, n in it.product(pools, ops, [50, 200], [2, 3, 4]):
    vals = []
    for s in range(3):
        g = get(p, o, k, s)
        ix = np.array(list(it.combinations(range(len(g["v"])), n)))
        pred = np.stack([g[m][ix] for m in methods + ["mse", "bare"]], 2)
        w = pred == pred.min(1, keepdims=True)
        w = w / w.sum(1, keepdims=True)

        def ev(t):
            v = g[t][ix]
            return np.stack(
                [
                    (w * (v == v.min(1, keepdims=True))[:, :, None]).sum(1),
                    (w * v[:, :, None]).sum(1),
                ],
                2,
            )

        tr = ev("mse")
        te = np.mean([ev(t) for t in test], axis=0)
        vals.append(np.concatenate([tr, te], 2))
    vals = np.vstack(vals)
    res[p, o, k, n] = vals.mean(0)
    points[p, o, k, n] = vals
d.mkdir(exist_ok=True)
for o in ops if __name__ == "__main__" else []:
    a = np.array([x for k, x in res.items() if k[1] == o])
    for j in [0, 2]:
        print(
            o, j, "acc", a[:, :, j].mean(0)[:4] * 100, "err", a[:, :, j + 1].mean(0)[:4]
        )
        for m in [0, 1]:
            red = 1 - a[:, 2, j + 1] / a[:, m, j + 1]
            print(m, sum(red > 1e-12), np.median(red[red > 1e-12]) * 100)
    for p in pools:
        print(
            p, o, "200 N4", np.round(res[p, o, 200, 4][:3, [0, 2, 3]] * 100, 2).tolist()
        )
if __name__ == "__main__":
    with open(d / "stats.csv", "w") as f:
        a = csv.writer(f)
        a.writerow(
            [
                "pool",
                "opt",
                "k",
                "N",
                "method",
                "train_acc",
                "train_mse",
                "test_acc",
                "test_rel",
            ]
        )
        for key, v in res.items():
            for i, m in enumerate(methods + ["train_best", "bare"]):
                if i != 4 or key[:2] == ("H", "Adam"):
                    a.writerow([*key, m, *v[i]])
