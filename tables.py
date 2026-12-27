"""Recompute the numerical summaries from published experiment records."""

import csv
import os
import json
from pathlib import Path
import numpy as np
from rasp import evaluate, log_score

root = Path(os.environ.get("RASP_WORK", Path(__file__).resolve().parent))
data = root / "data"
out = root / "outputs"
out.mkdir(exist_ok=True)
pools = json.loads((data / "pools.json").read_text())
rules = ("intuition", "s0", "spectrum")
rows = list(csv.DictReader((data / "settings.csv").open()))
assert len(rows) == 120 and len(pools) == 20
gd = [x for k, p in pools.items() if k.startswith("GD") for x in p["candidates"]]
assert len(gd) == 348
print(
    "GD sources reaching tolerance",
    sum(x["source_mse"] <= 1e-4 for x in gd),
    "/",
    len(gd),
)
timing = []
for key, pool in pools.items():
    group = pool["candidates"]
    if key.startswith("GD"):
        top = max(max(x["spectrum"]["lam"]) for x in group)
        for x in group:
            a = x["spectrum"]
            for k in (0, 50, 200):
                pred = log_score(a["lam"], a["c2"], k / top, 256)
                np.testing.assert_allclose(
                    pred, x["log_score_exponential"][k], atol=1e-10
                )
    elif "source_coefficient" in key:
        prep, train = np.mean([[x["prep"], x["train"]] for x in group], axis=0) * 1000
        timing.append([key, prep, train, 100 * prep / train])
with (out / "timing.csv").open("w") as fp:
    w = csv.writer(fp)
    w.writerow(["pool", "preparation_ms", "training_ms", "share_percent"])
    w.writerows(timing)
for row in rows:
    key = "-".join(row[k] for k in ("opt", "pool", "problem"))
    group = pools[key]["candidates"]
    k = int(row["k"])
    seeds = sorted({x["seed"] for x in group})
    metrics = []
    for seed in seeds:
        g = [x for x in group if x["seed"] == seed]
        scores = [
            [
                round(x["intuition"], 12),
                x["mse0"],
                x["log_score_exponential"][k if row["opt"] == "GD" else str(k)],
            ]
            for x in g
        ]
        metrics.append(evaluate(scores, [x["curve"][k] for x in g], int(row["N"])))
    m = np.mean(metrics, axis=0).ravel()
    np.testing.assert_allclose(
        m, list(map(float, list(row.values())[5:])), atol=1e-12, err_msg=str(row)
    )
    row.update(zip(list(row)[5:], m))
with (out / "selection.csv").open("w") as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for opt in ("GD", "Adam"):
    for task in ("function_fitting", "sine_gordon", "cubic_helmholtz", "bratu", "all"):
        s = [r for r in rows if r["opt"] == opt and task in (r["problem"], "all")]
        acc = [np.mean([r[m + "_acc"] for r in s]) * 100 for m in rules]
        print(opt, task, "accuracy", np.round(acc, 2))
        for m in rules[:2]:
            drop = np.array([100 * (1 - r["spectrum_mse"] / r[m + "_mse"]) for r in s])
            wins = drop[drop > 1e-10]
            print(m, len(wins), len(s), "median drop (%)", np.median(wins))
