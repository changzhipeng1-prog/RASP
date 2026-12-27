"""Build plotting inputs in an isolated directory. Never read the paper snapshot."""

import csv
import itertools as it
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

TASKS = ("function_fitting", "sine_gordon", "cubic_helmholtz", "bratu")
RULES = ("intuition", "s0", "spectrum")
ROOT = Path(__file__).resolve().parents[1]


def jobs():
    yield "fixed.npz", ["width", "fixed"]
    yield "width.csv", ["width", "trained"]
    yield "reversal.json", ["reversal"]
    for opt in ["GD", "Adam"]:
        for task in TASKS:
            for pool in ["source_coefficient", "source_function", "network_width"]:
                if pool == "network_width" and task not in TASKS[:2]:
                    continue
                yield f"{opt}-{pool}-{task}.json", ["pools", task, pool, opt]
    yield "GD-hard-sine_gordon.json", ["pools", "sine_gordon", "hard", "GD"]
    for name in ["elliptic", "heat"]:
        yield name + ".csv", ["operators", name]


def train(folder):
    """Run sequentially. Only atomically completed tasks are reusable."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Full reproduction needs CUDA for both operator problems.")
    folder.mkdir(exist_ok=True, parents=True)
    for name, (module, *args) in jobs():
        dest = folder / name
        if dest.exists():
            print("Reusing", dest, flush=True)
            continue
        print("Generating", name, flush=True)
        subprocess.run(
            [sys.executable, "-m", "experiments." + module, *args],
            cwd=folder,
            check=True,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
        )
        (folder / "outputs" / name).replace(dest)


def write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False) + "\n")


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fixed(raw, d):
    d.mkdir(exist_ok=True)
    summary, crossings = [], []
    with np.load(raw / "fixed.npz") as z:
        np.savez(d / "results.npz", **z)
        early = {}
        for m in (8, 16, 32, 64, 128):
            lam = z[f"M{m}_lambda"]
            pos = lam[lam > 1e-12]
            summary.append(
                dict(M=m, trace=lam.sum(), rank=len(pos), lambda_min=min(pos))
            )
            y = z[f"M{m}_mse"]
            early[f"M{m}_mse"] = y
            early["steps"] = np.arange(len(y))
            for eps in (0.1, 0.01):
                crossings.append(
                    dict(M=m, threshold=eps, first_step=np.flatnonzero(y <= eps)[0])
                )
        np.savez(d / "early_curves.npz", **early)
    save_csv(d / "summary.csv", summary)
    save_csv(d / "crossing_steps.csv", crossings)


def subsets(g, k, n):
    """Per-subset hit probability and error, averaging tied choices."""
    ids = np.array(list(it.combinations(range(len(g)), n)))
    values = np.array(
        [
            [round(x["intuition"], 12), x["mse0"], x["log_score_exponential"][k]]
            for x in g
        ]
    )[ids]
    loss = np.array([x["curve"][k] for x in g])[ids, None]
    mask = values == values.min(axis=1, keepdims=True)
    weights = mask / mask.sum(axis=1, keepdims=True)
    best = loss == loss.min(axis=1, keepdims=True)
    return np.stack([(weights * a).sum(axis=1) for a in (best, loss)], axis=-1)


def selection(pools, d):
    rows, sweep, bubbles = [], [], []
    dev, stats = {}, {}
    for key, entry in pools.items():
        opt, pool, task = key.split("-")
        width = pool == "network_width"
        group = entry["candidates"]
        seeds = [[x for x in group if x["seed"] == i] for i in range(5 if width else 3)]
        if any(len(g) != (6 if width else 12) for g in seeds):
            raise ValueError(f"Invalid seed groups for {key}")
        stats[key] = {}
        counts = [Counter(), Counter()]
        sg = task == "sine_gordon"
        for k in (50, 200):
            if opt == "GD":
                err = [
                    abs(x["log_score_exponential"][k] - math.log(x["curve"][k]))
                    / math.log(10)
                    for x in group
                ]
                dev.setdefault(key, {})[f"k{k}"] = {
                    "abs_log10_dev": {"n": len(group), "median": float(np.median(err))}
                }
            for n in range(2, 13 if sg and not width else 5):
                block = np.stack([subsets(g, k, n) for g in seeds])
                avg = block.mean(1).mean(0)
                metrics = {
                    f"{rule}_{field}": avg[j, i]
                    for j, rule in enumerate(RULES)
                    for i, field in enumerate(("acc", "mse"))
                }
                if sg and not width:
                    sweep.append(
                        dict(opt=opt, pool=pool, k=k, N=n, seed="mean", **metrics)
                    )
                if n > 4:
                    continue
                rows.append(dict(opt=opt, problem=task, pool=pool, k=k, N=n, **metrics))
                stats[key][f"k{k}/N{n}"] = dict(
                    subsets_per_seed=[block.shape[1]] * len(seeds),
                    methods={
                        r: dict(strict_accuracy=avg[j, 0]) for j, r in enumerate(RULES)
                    },
                )
                if sg:
                    for j in range(2):
                        counts[j].update(
                            map(tuple, block[:, :, [j, 2], 1].reshape(-1, 2))
                        )
        if sg:
            for rule, count in zip(RULES, counts):
                bubbles.append(
                    dict(
                        optimizer=opt,
                        factor=pool,
                        baseline=rule,
                        observations=sum(count.values()),
                        points=[
                            dict(x=x, y=y, count=v)
                            for (x, y), v in sorted(count.items())
                        ],
                    )
                )
        if opt == "Adam":
            for x in group:
                x["log_score_exponential"] = {
                    str(k): x["log_score_exponential"][k] for k in (50, 200)
                }
    coords = [p[k] for b in bubbles for p in b["points"] for k in ("x", "y")]
    write(
        d / "sg_pairs.json",
        dict(
            bubbles=bubbles,
            axis_limits=[min(1e-6, min(coords) * 0.8), max(10, max(coords) * 1.2)],
        ),
    )
    write(d / "diagnostics/fullpool_deviation.json", dev)
    write(d / "diagnostics/recompute.json", stats)
    write(d / "pools.json", pools)
    save_csv(d / "settings.csv", rows)
    save_csv(d / "sg_subset_sweep.csv", sweep)


def diagnostics(raw, pools, d):
    rec = json.loads((raw / "reversal.json").read_text())
    pair = dict(kind="single", ratio=5)
    for name in "AB":
        a = rec[name]
        pair[name] = dict(
            mse_actual=a["curve"],
            mse_pred_K0=a["prediction"],
            energy_frac_slow_K0=a["energy_frac_slow_K0"],
            energy_frac_fast_K0=a["energy_frac_fast_K0"],
        )
    write(d / "constructed.json", [dict(testbed="ff", n=256, pairs=[pair])])
    key = "GD-source_coefficient-function_fitting"
    q = dict(seed=0, curves={}, drift_200={}, cumulative_energy={}, mse0=[])
    snapshots = {}
    for task, ratios in [("function_fitting", (0.7, 1.5)), ("bratu", (1.5, 0.5))]:
        group = pools["GD-source_coefficient-" + task]["candidates"]
        records = []
        for label, rho in zip(("lower_s0", "higher_s0"), ratios):
            (x,) = [
                c for c in group if c["seed"] == 0 and c["relative_coefficient"] == rho
            ]
            tag = f"{task}-{rho}"
            snap = [dict(k=int(k), drift_J=v) for k, v in x["drift"].items()]
            pred = np.exp(x["log_score_exponential"]).tolist()
            if task == "bratu":
                records.append(
                    dict(tag=tag, actual=x["curve"], prediction=pred, snapshots=snap)
                )
                continue
            snapshots[tag] = dict(snapshots=snap)
            q[label] = tag
            q["mse0"].append(x["mse0"])
            q["curves"][label] = x["curve"]
            q["curves"]["pred_" + label] = pred
            q["drift_200"][label] = x["drift"]["200"]
            l, c = [np.asarray(x["spectrum"][k]) for k in ("lam", "c2")]
            energy = {str(t): c[l <= t * l.max()].sum() / 2 for t in (0.001, 0.01, 0.1)}
            energy["total_half_sse"] = c.sum() / 2
            q["cumulative_energy"][label] = {"k0": {"same_time_K": energy}}
    write(d / "gd_bratu_coefficient_prediction_failure.json", dict(candidates=records))
    write(d / "gd_selected_jacobian_snapshots.json", snapshots)
    write(d / "diagnostics/natural_counterexamples.json", dict(pools={key: q}))
    write(d / "random_gd_control.json", dict(seed=0, mse=pools[key]["random"][0]))
    write(
        d / "function_fitting.json",
        dict(
            records=[
                dict(seed=i, mse=v)
                for i, v in enumerate(
                    pools["Adam-source_coefficient-function_fitting"]["random"]
                )
            ]
        ),
    )
    write(
        d / "sg_xavier_control.json",
        {
            k: dict(curves=v["random"])
            for k, v in pools.items()
            if k.startswith("GD") and k.endswith("sine_gordon") and "width" not in k
        },
    )


def assemble(raw, d):
    missing = [name for name, _ in jobs() if not (raw / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing training outputs: " + ", ".join(missing))
    (d / "diagnostics").mkdir(parents=True, exist_ok=True)
    pools = {
        Path(name).stem: json.loads((raw / name).read_text())
        for name, cmd in jobs()
        if cmd[0] == "pools"
    }
    hard = pools.pop("GD-hard-sine_gordon")["candidates"]
    ids = [dict(tag=f"sg{i}", checkpoint_index=i) for i in range(len(hard))]
    write(d / "sine_gordon.json", dict(records=ids))
    save_csv(
        d / "sg_scores.csv",
        [
            dict(
                k=200,
                seed=x["seed"],
                tag=ids[i]["tag"],
                distance=x["intuition"],
                s0=x["mse0"],
                RASP=x["log_score_exponential"][200],
                train=x["curve"][200],
                test=x["test"],
            )
            for i, x in enumerate(hard)
        ],
    )
    for name in ["width", "elliptic", "heat"]:
        with (raw / (name + ".csv")).open() as fp:
            rows = list(csv.DictReader(fp))
        if name == "width":
            save_csv(d / "width.csv", rows)
        elif name == "elliptic":
            operators = rows
        else:
            save_csv(d / "operators.csv", operators + rows)
    fixed(raw, d / "fixed")
    diagnostics(raw, pools, d)
    selection(pools, d)
