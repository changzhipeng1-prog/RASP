"""Regenerate the two operator coefficient pools. Requires one CUDA device."""

import argparse
import copy
import csv
from pathlib import Path
import torch
from rasp import elliptic, heat
from .networks import Operator, build_model, data
from .pools import RATIOS


def prepare(m, target, is_heat):
    a, q, y = target
    if is_heat:
        r, kernel, _ = heat.op(m, target)
        gd, adam = [heat.calc(r, kernel, b) for b in (False, True)]
        mse = r.square().mean().item()

        def predict(mode, rate):
            v = adam if mode == "Adam" else gd
            return heat.quad(v["a"], v["b"], rate)[0] * mse

        return gd["top"], mse, predict
    z = elliptic.initial_spectra(m, a, q, y, 1e-8, y.numel())
    assert z["finite"]

    def predict(mode, rate):
        u = "A" if mode == "Adam" else ""
        steps = y.new_tensor([50, 200])
        return (
            elliptic.log_scores(
                z["lam" + u + "_bar"], z["c2" + u], z["null"], rate, y.numel(), steps
            )
            .exp()
            .tolist()
        )

    return float(z["lam_bar"].max()), z["mse0"], predict


def run(is_heat, dest):
    assert torch.cuda.is_available()
    target = data(is_heat)
    tests = {f"test{s}": data(is_heat, 0.1, s, True) for s in [62410, 62411, 62412]}
    candidates = []
    for seed in range(3):
        for rho in RATIOS:
            if is_heat:
                m = (
                    Operator(
                        dict(model=dict(sensors=32, width=64, latent=32, depth=2)), seed
                    )
                    .double()
                    .cuda()
                )
            else:
                m = build_model(32, 64, 32, 2, seed, "cuda", torch.float64)
            x, q, y = data(is_heat, 0.1 * rho)
            opt = torch.optim.Adam(m.parameters(), lr=0.001)
            for _ in range(30000 if is_heat else 10000):
                opt.zero_grad()
                ((m(x, q) - y).square().mean() / 2).backward()
                opt.step()
            candidates.append((seed, rho, m, *prepare(m, target, is_heat)))
    rate = 0.1 / max(c[3] for c in candidates)
    rows = []
    for seed, rho, source, _, s0, predict in candidates:
        for mode, cls, lr in [
            ("GD", torch.optim.SGD, rate),
            ("Adam", torch.optim.Adam, 0.001),
        ]:
            m = copy.deepcopy(source)
            opt = cls(m.parameters(), lr=lr)
            score = dict(zip([50, 200], predict(mode, lr)))
            bare = dict(zip([50, 200], predict("GD", lr)))
            x, q, y = target
            for step in range(201):
                opt.zero_grad()
                mse = (m(x, q) - y).square().mean()
                if step in score:
                    with torch.no_grad():
                        errors = {
                            k: float((m(a, b) - v).norm() / v.norm())
                            for k, (a, b, v) in tests.items()
                        }
                    rows.append(
                        dict(
                            pool="H" if is_heat else "E",
                            opt=mode,
                            k=step,
                            seed=seed,
                            v=rho,
                            prior=round(abs(rho - 1), 12),
                            s0=s0,
                            score=score[step],
                            mse=mse.item(),
                            **errors,
                            bare=bare[step] if mode == "Adam" and is_heat else 0,
                        )
                    )
                if step < 200:
                    (mse / 2).backward()
                    opt.step()
    with dest.open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("problem", choices=["elliptic", "heat"])
    name = parser.parse_args().problem
    Path("outputs").mkdir(exist_ok=True)
    run(name == "heat", Path("outputs") / (name + ".csv"))
