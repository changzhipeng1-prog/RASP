"""Replay the archive or build all tables and figures from new training runs."""

from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
out = root / "outputs"
out.mkdir(exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")
parser = argparse.ArgumentParser()
parser.add_argument(
    "target", choices=["all", "tables", "figures", "check"], default="all", nargs="?"
)
choice = parser.add_mutually_exclusive_group()
choice.add_argument(
    "--train",
    action="store_true",
    help="Run all experiments, then analyze their outputs",
)
choice.add_argument(
    "--from-runs", action="store_true", help="Analyze all 26 raw files without training"
)
parser.add_argument("--run-dir", type=Path, default=out / "raw")
args = parser.parse_args()
os.environ.pop("RASP_WORK", None)
if args.train or args.from_runs:
    from experiments.pipeline import train, assemble

    raw = args.run_dir.resolve()
    if args.train:
        train(raw)
    work = root / "outputs" / "regenerated"
    assemble(raw, work / "data")
    os.environ["RASP_WORK"] = str(work)
    out = work / "outputs"
    out.mkdir(exist_ok=True)
else:
    for line in (root / "data/SHA256SUMS").read_text().splitlines():
        expected, path = line.split("  ", 1)
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError("Modified input: " + path)
    print("Input checksums verified", flush=True)


def run(script):
    print("Running", script, flush=True)
    subprocess.run([sys.executable, str(script)], check=True, cwd=root)


if args.target in ("all", "tables", "check"):
    run("tables.py")
    run("plots/results.py")
if args.target in ("all", "figures"):
    for script in sorted((root / "plots").glob("*.py")):
        if script.stem.startswith(("fig", "sm")):
            run(script)
    for stem in (
        "setup_counterexample residual_energy width_fixed_feature width_test_budget "
        "gd_pool_errors sg_main_selection sg_candidates sg_test_selection "
        "deeponet_coefficients elliptic_gd_selection gd_jacobian_pairs "
        "sg_sweep_all heat_control_unified"
    ).split():
        for kind in ("pdf", "png"):
            if not (out / (stem + "." + kind)).is_file():
                raise FileNotFoundError(stem + "." + kind)
    print("13 figures written to", out)
