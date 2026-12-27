"""Figure 3 uses a constant kernel. Figure 4 updates all parameters."""

import argparse
import csv
from pathlib import Path
import numpy as np


def fixed():
    x = np.linspace(-1, 1, 1024)
    knots = np.random.default_rng(0).choice(x[1:-1], size=128, replace=False)
    y = np.exp(x) * np.sin(x) / np.sqrt(len(x))
    out = {}
    for m in [8, 16, 32, 64, 128]:
        b = np.maximum(x[:, None] - knots[:m], 0) / np.sqrt(len(x) * m)
        u, s, _ = np.linalg.svd(b, full_matrices=False)
        lam = s**2
        c = u.T @ y
        floor = np.linalg.norm(y - u @ c) ** 2
        steps = np.arange(5001)
        curve = floor + (1 - lam) ** (2 * steps[:, None]) @ (c**2)
        out[f"M{m}_floor"] = floor
        out[f"M{m}_lambda"] = lam
        out[f"M{m}_energy0"] = c**2
        out[f"M{m}_mse"] = curve
        print(
            m,
            lam.sum(),
            sum(lam > 1e-12),
            lam[lam > 1e-12].min(),
            [next(iter(np.flatnonzero(curve <= t)), None) for t in [0.1, 0.01]],
        )
    np.savez("outputs/fixed.npz", **out)


def trained():
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)

    def grid(q):
        t = tensor(-1 + (2 * np.arange(q) + 1) / q)
        x = torch.cartesian_prod(t, t)
        return x, torch.sin(torch.pi * x[:, 0] * x[:, 1])

    x, y = grid(32)
    test, truth = grid(128)
    with open("outputs/width.csv", "w") as fp:
        w = csv.writer(fp)
        w.writerow(["seed", "width", "step", "train_mse", "test_mse"])
        for seed in range(3):
            rng = np.random.default_rng(seed)

            def draw():
                return [
                    rng.normal(size=(256, 2)) * 3,
                    rng.normal(size=256),
                    rng.normal(size=256),
                ]

            first = draw()
            bias = rng.normal()
            units = [np.concatenate(pair) for pair in zip(first, draw())]
            for m in (8, 16, 32, 64, 128, 256, 512):
                params = [torch.nn.Parameter(tensor(z[:m]).clone()) for z in units]
                params.append(torch.nn.Parameter(tensor(bias)))
                W, b, a, c = params

                def predict(z):
                    return torch.tanh(z @ W.T + b) @ a / np.sqrt(m) + c

                opt = torch.optim.SGD(params, lr=0.3)
                for k in range(5001):
                    opt.zero_grad()
                    mse = (predict(x) - y).square().mean()
                    if k in [100, 200, 1000, 5000]:
                        with torch.no_grad():
                            w.writerow(
                                [
                                    seed,
                                    m,
                                    k,
                                    mse.item(),
                                    float((predict(test) - truth).square().mean()),
                                ]
                            )
                    if k < 5000:
                        (mse / 2).backward()
                        opt.step()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["fixed", "trained"])
    Path("outputs").mkdir(exist_ok=True)
    (fixed if p.parse_args().mode == "fixed" else trained)()
