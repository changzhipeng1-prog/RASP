import torch
from torch import nn
import numpy as np


def _mlp(d_in, width, d_out, depth, seed):
    torch.manual_seed(seed)
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.Tanh()]
        d = width
    layers += [nn.Linear(d, d_out)]
    net = nn.Sequential(*layers)
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)
    return net


class DeepONet(nn.Module):
    def __init__(self, m_sensors, width=40, latent=40, depth=2, seed=0):
        super().__init__()
        self.branch = _mlp(m_sensors, width, latent, depth, seed)
        self.trunk = _mlp(1, width, latent, depth, seed + 777)
        self.b0 = nn.Parameter(torch.zeros(1, dtype=torch.float64))

    def forward(self, u0, y):
        b = self.branch(u0)  # (B, latent)
        t = self.trunk(y)  # (P, latent)
        return b @ t.T + self.b0  # (B, P)


def build_model(m_sensors, width, latent, depth, seed, device, dtype):
    return DeepONet(m_sensors, width, latent, depth, seed).to(
        device=device, dtype=dtype
    )


class Operator(nn.Module):
    def __init__(self, p, seed):
        super().__init__()
        m = p["model"]
        self.branch = _mlp(m["sensors"], m["width"], m["latent"], m["depth"], seed)
        self.trunk = _mlp(2, m["width"], m["latent"], m["depth"], seed + 777)
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, a, q):
        return self.branch(a) @ self.trunk(q).T + self.bias


times = [0.05, 0.15, 0.30, 0.5]


def data(h, nu=0.1, seed=62401, dense=False):
    c = np.random.default_rng(seed).normal(size=(1024 if seed == 62401 else 128, 8))
    k = np.arange(1, 9)
    lam = (k * np.pi / 2) ** 2

    def basis(x):
        return np.sin(np.pi * (x[:, None] + 1) * k[None, :] / 2)

    a = c @ basis(np.linspace(-1, 1, 32)).T
    x = (
        -1 + (np.arange(129) + 0.5) * 2 / 129
        if dense
        else (np.linspace(-1, 1, 34)[1:-1] if h else np.linspace(-1, 1, 64))
    )
    if h:
        xx, tt = np.meshgrid(x, times, indexing="ij")
        q = np.stack([xx.ravel(), tt.ravel()], 1)
        y = c @ (basis(q[:, 0]) * np.exp(-nu * q[:, 1, None] * lam)).T
    else:
        q = x[:, None]
        y = (c / (1 + nu * lam)) @ basis(x).T
    return tuple(torch.from_numpy(z).cuda() for z in (a, q, y))
