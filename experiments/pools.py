"""Portable implementation of the fitting, PINN and hard boundary runs."""

import argparse
import itertools
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from rasp import spectrum, log_score
from .networks import _mlp

RATIOS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.05, 1.1, 1.2, 1.3, 1.4, 1.5]
WIDTHS = [16, 32, 64, 128, 256, 512]
PROFILES = list(itertools.product([2, 3], [-0.5, -0.3, -0.1, 0.1, 0.3, 0.5]))
TASKS = ["function_fitting", "sine_gordon", "cubic_helmholtz", "bratu"]


def residual(model, task, rho=1.0, profile=(2, 0.0), hard=False, n=256):
    x = torch.linspace(
        -1, 1, n, dtype=torch.float64, device=next(model.parameters()).device
    )
    h, b = profile
    if task == "function_fitting":
        t = 2 * math.pi * x
        y = 0.75 * rho * (t.sin() + b * (h * t).sin()) / math.sqrt(1 + b * b) + x + 1
        return model(x[:, None]).flatten() - y

    def reaction(z, ratio):
        if task == "bratu":
            return ratio * (torch.exp(z) - 1)
        if task == "sine_gordon":
            return 2 * ratio * z.sin()
        return 2 * ratio * z + z**3

    a = 0.75 / math.sqrt(1 + b * b)
    t = math.pi * x[1:-1]
    y = a * (t.sin() + b * (h * t).sin())
    f = 0.1 * a * math.pi**2 * (t.sin() + h * h * b * (h * t).sin()) + reaction(y, 1.0)
    x.requires_grad_()
    u = model(x[:, None]).flatten()
    if hard:
        u = u * (1 - x * x)

    def derivative(z):
        return torch.autograd.grad(z.sum(), x, create_graph=True)[0]

    r = (-0.1 * derivative(derivative(u)) + reaction(u, rho))[1:-1] - f
    return r if hard else torch.cat([r, u[[0, -1]]])


def jacobian(m, r):
    eye = torch.eye(len(r), device=r.device, dtype=r.dtype)
    parts = []
    for block in eye.split(16):
        grads = torch.autograd.grad(
            r,
            tuple(m.parameters()),
            grad_outputs=block,
            retain_graph=True,
            is_grads_batched=True,
        )
        parts.append(torch.cat([g.reshape(len(block), -1) for g in grads], 1))
    return torch.cat(parts).cpu().numpy()


def pretrain(m, fn, adam, reference=False):
    opt = torch.optim.Adam(m.parameters(), lr=0.002)
    limit = 10000 if adam or reference else 30000
    for k in range(limit):
        opt.zero_grad()
        r = fn(m)
        hit = not adam and float(r.detach().square().mean()) <= 1e-4
        if hit and not reference:
            return k
        (r.square().sum() / 2).backward()
        opt.step()
        if hit:
            return k + 1
    return limit


def trajectory(m, fn, lr, adam, drift=False):
    opt = (torch.optim.Adam if adam else torch.optim.SGD)(m.parameters(), lr=lr)
    curve, shifts = [], {}
    for k in range(201):
        opt.zero_grad()
        r = fn(m)
        if drift and k in (0, 10, 20, 30, 50, 100, 200):
            j = jacobian(m, r)
            if not k:
                j0 = j
            shifts[k] = float(np.linalg.norm(j - j0) / np.linalg.norm(j0))
        curve.append(r.detach().square().mean().item())
        if k < 200:
            (r.square().sum() / 2).backward()
            opt.step()
    return curve, shifts


def run(task, pool, mode):
    hard = pool == "hard"
    adam = mode == "Adam"
    if hard and (task != "sine_gordon" or adam):
        raise ValueError("Hard boundaries are used only for Sine-Gordon GD.")
    if pool == "network_width" and task not in TASKS[:2]:
        raise ValueError("No width experiment for this task.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target = lambda net: residual(net, task, hard=hard)
    specs = [(128, v, (2, 0.0)) for v in RATIOS]
    if pool == "source_function":
        specs = [(128, 1.0, p) for p in PROFILES]
    if pool == "network_width":
        specs = [(w, 1.0, (2, 0.3)) for w in WIDTHS]
    group = []
    for seed in range(5 if pool == "network_width" else 3):
        for w, rho, p in specs:
            m = _mlp(1, w, 1, 2, seed).double().to(device)
            source = lambda net: residual(net, task, rho, p, hard)
            steps = pretrain(m, source, adam)
            start = time.perf_counter()
            r = target(m)
            a = r.detach().cpu().numpy()
            l, c = spectrum(a, jacobian(m, r), adam=adam)
            prep = time.perf_counter() - start
            prior = abs(rho - 1)
            if pool == "network_width":
                prior = -w
            if pool == "source_function":
                blank = _mlp(1, w, 1, 2, seed).double().to(device)
                for par in blank.parameters():
                    par.detach().zero_()
                y = residual(blank, task, n=2049)
                z = residual(blank, task, rho, p, n=2049)
                prior = float(((z - y).norm() / y.norm()).detach())
            meta = dict(
                seed=seed,
                width=w,
                relative_coefficient=rho,
                profile=p,
                prep=prep,
                source_steps=steps,
                source_mse=source(m).detach().square().mean().item(),
                intuition=round(prior, 12),
            )
            group.append((m, l, c, meta))
    lr = 0.001 if adam else 1 / max(l[-1] for _, l, _, _ in group)
    result = []
    for m, l, c, row in group:
        if not adam:
            row["spectrum"] = dict(lam=l.tolist(), c2=c.tolist())
        start = time.perf_counter()
        curve, shift = trajectory(
            m,
            target,
            lr,
            adam,
            not adam
            and row["seed"] == 0
            and pool == "source_coefficient"
            and task in ("bratu", "function_fitting"),
        )
        row["train"] = time.perf_counter() - start
        row.update(
            curve=curve,
            mse0=curve[0],
            drift=shift,
            eta=lr,
            log_score_exponential=[
                float(log_score(l, c, lr * k, len(l))) for k in range(201)
            ],
        )
        if hard:
            x = torch.linspace(-1, 1, 2049, device=device, dtype=torch.float64)
            y = 0.75 * torch.sin(math.pi * x)
            with torch.no_grad():
                row["test"] = float(
                    ((1 - x * x) * m(x[:, None]).flatten() - y).norm() / y.norm()
                )
        result.append(row)
    controls = []
    if (task == "function_fitting" and pool == "source_coefficient") or (
        task == "sine_gordon"
        and not adam
        and pool in ["source_coefficient", "source_function"]
    ):
        for seed in range(3):
            m = _mlp(1, 128, 1, 2, seed).double().to(device)
            controls.append(trajectory(m, target, lr, adam)[0])
    return dict(candidates=result, random=controls)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument(
        "pool",
        choices=["source_coefficient", "source_function", "network_width", "hard"],
    )
    p.add_argument("optimizer", choices=["GD", "Adam"])
    args = p.parse_args()
    dest = Path("outputs")
    dest.mkdir(exist_ok=True)
    name = "-".join([args.optimizer, args.pool, args.task])
    (dest / (name + ".json")).write_text(
        json.dumps(run(args.task, args.pool, args.optimizer), allow_nan=False)
    )
