"""Controlled fitting pair only. Use the common reference kernel to predict both curves."""

import copy
import json
from pathlib import Path
import numpy as np
import torch
from .networks import _mlp
from .pools import pretrain, trajectory, residual, jacobian


def fit(m):
    return residual(m, "function_fitting")


def state(m):
    r = fit(m)
    j = jacobian(m, r)
    lam, v = np.linalg.eigh(j @ j.T)
    return r.detach().cpu().numpy(), j, lam.clip(0), v


def realize(m, wanted):
    pars = list(m.parameters())
    for _ in range(8):
        r, j, l, v = state(m)
        err = wanted - r
        if np.linalg.norm(err) <= 1e-6 * np.linalg.norm(wanted):
            break
        keep = l > 3.89e-5 * l[-1]
        q = v[:, keep]
        delta = j.T @ (q @ ((q.T @ err) / l[keep]))
        old = torch.nn.utils.parameters_to_vector(pars).detach()
        step = old.new_tensor(delta)
        for i in range(12):
            torch.nn.utils.vector_to_parameters(old + step * 2.0 ** (-i), pars)
            if np.linalg.norm(fit(m).detach().cpu().numpy() - wanted) < np.linalg.norm(
                err
            ):
                break
        else:
            torch.nn.utils.vector_to_parameters(old, pars)
            break
    return m


if __name__ == "__main__":
    model = (
        _mlp(1, 128, 1, 2, 0)
        .double()
        .to("cuda" if torch.cuda.is_available() else "cpu")
    )
    pretrain(model, fit, False, reference=True)
    r, j, l, v = state(model)
    result = {}
    for name, ratio, energy in [("A", 3.89e-4, 2), ("B", 0.133, 14)]:
        q = v[:, np.argmin(abs(l / l[-1] - ratio))]
        if q @ r < 0:
            q = -q
        c = q @ r
        wanted = r + (np.sqrt(c * c + energy * (r @ r)) - c) * q
        m = realize(copy.deepcopy(model), wanted)
        initial = fit(m).detach().cpu().numpy()
        weights = (v.T @ initial) ** 2
        pred = np.exp(-2 * np.arange(201)[:, None] * l / l[-1]) @ weights / len(r)
        actual, _ = trajectory(m, fit, 1 / l[-1], False)
        result[name] = dict(
            energy_frac_slow_K0=float(
                weights[l <= l[-1] * 0.001].sum() / weights.sum()
            ),
            energy_frac_fast_K0=float(weights[l >= l[-1] * 0.03].sum() / weights.sum()),
            prediction=pred.tolist(),
            curve=actual,
            relative_mismatch=float(
                np.linalg.norm(initial - wanted) / np.linalg.norm(wanted)
            ),
        )
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/reversal.json").write_text(json.dumps(result))
