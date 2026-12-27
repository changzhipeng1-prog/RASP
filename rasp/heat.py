"""Matrix-free heat operator and Lanczos quadrature."""

import numpy as np
import torch


def sub(net, x):
    w, v, u = [net[i].weight.detach() for i in (0, 2, 4)]
    a = net[:2](x)
    b = net[2:4](a)
    y = net[4](b)
    da = 1 - a * a
    db = 1 - b * b

    def reverse(z):
        g = z @ u * db
        f = g @ v * da
        return [f.T @ x, f.sum(0), g.T @ a, g.sum(0), z.T @ b, z.sum(0)]

    def forward(dw, bi, dv, bj, du, bk):
        return (
            ((((x @ dw.T + bi) * da) @ v.T + a @ dv.T + bj) * db) @ u.T + b @ du.T + bk
        )

    return y, reverse, forward


@torch.no_grad()
def op(m, d):
    x, q, y = d
    B, rb, fb = sub(m.branch, x)
    T, rt, ft = sub(m.trunk, q)
    r = (m(x, q) - y).flatten()
    n = r.numel()

    def jt(z):
        z = z.view_as(y)
        return [z.sum()] + rb(z @ T) + rt(z.T @ B)

    g = [z / n for z in jt(r)]

    def kern(z, adam):
        a = jt(z)
        if adam:
            a = [p / (b.abs() + 1e-8) for p, b in zip(a, g)]
        return (a[0] + fb(*a[1:7]) @ T.T + B @ ft(*a[7:]).T).flatten() / n

    return r, kern, torch.cat([z.flatten() for z in g])


def quad(a, b, rate):
    z = torch.tensor(b, dtype=torch.float64, device="cuda")
    T = (
        torch.diag(torch.tensor(a, dtype=torch.float64, device="cuda"))
        + torch.diag(z, 1)
        + torch.diag(z, -1)
    )
    w, V = torch.linalg.eigh(T)
    return np.array(
        [
            float(V[0].square() @ torch.exp(-2 * rate * k * w.clamp_min(0)))
            for k in [50, 200]
        ]
    ), float(w[-1])


def calc(r, kern, adam):
    # Gauss and left Gauss-Radau bounds for exp(-t K) with K positive semidefinite
    n = r.numel()
    limit = min(n, 1408 if adam else 96)
    Q = torch.empty((limit, n), dtype=r.dtype, device=r.device)
    q = r / r.norm()
    a = []
    b = []
    prev = 0.0
    piv = 0.0
    for j in range(limit):
        Q[j] = q
        z = kern(q, adam)
        a.append(float(q @ z))
        if j:
            z -= b[-1] * Q[j - 1]
        z -= a[-1] * q
        for _ in range(2):
            z -= Q[: j + 1].T @ (Q[: j + 1] @ z)
        beta = float(z.norm())
        offset = b[-1] ** 2 / piv if j and piv > 0 else 0.0
        piv = a[-1] - offset
        if beta < 1e-13 or (j + 1) % 32 == 0 or j == limit - 1:
            rate = 0.001 if adam else 0.1 / max(a)
            lo, top = quad(a, b, rate)
            hi, _ = quad(a[:-1] + [offset], b, rate)
            gap = float(np.max(abs(hi - lo) / np.maximum(lo, 1e-16)))
            if (
                (gap < 1e-7 and (adam or abs(top - prev) < 1e-9 * top))
                or beta < 1e-13
                or j == n - 1
            ):
                return dict(a=a, b=b, gap=gap, top=top, steps=j + 1)
            prev = top
        b.append(beta)
        q = z / beta
    raise RuntimeError((adam, gap, top, j))
