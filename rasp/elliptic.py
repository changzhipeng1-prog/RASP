import math

import torch
from torch.func import functional_call, jacrev, vmap


def param_layout(model):
    names = [n for n, _ in model.named_parameters()]
    assert names == ["b0"] + [
        "branch." + k for k, _ in model.branch.named_parameters()
    ] + ["trunk." + k for k, _ in model.trunk.named_parameters()], names
    return names


def _per_sample_jacobian(net, x, chunk):
    p = {k: v.detach() for k, v in net.named_parameters()}
    f = lambda pp, xi: functional_call(net, pp, (xi.unsqueeze(0),)).squeeze(0)
    D = vmap(jacrev(f), in_dims=(None, 0), chunk_size=chunk)(p, x)
    return torch.cat(
        [D[k].reshape(x.shape[0], D[k].shape[1], -1) for k in p], dim=2
    )  # (samples, latent, parameters)


def jacobian(model, u0, y, chunk=256):
    """Residual Jacobian, rows ordered (function i, query q) -> i*Q + q, columns in model.named_parameters() order."""
    param_layout(model)
    with torch.no_grad():
        Bv = model.branch(u0)
        Tv = model.trunk(y)
    N, Q = u0.shape[0], y.shape[0]
    DB = _per_sample_jacobian(model.branch, u0, chunk)
    Jb = torch.einsum("ql,ila->iqa", Tv, DB).reshape(N * Q, -1)
    del DB
    DT = _per_sample_jacobian(model.trunk, y, chunk)
    Jt = torch.einsum("il,qla->iqa", Bv, DT).reshape(N * Q, -1)
    del DT
    return torch.cat(
        [torch.ones(N * Q, 1, dtype=Jb.dtype, device=Jb.device), Jb, Jt], dim=1
    )


def thin_factor(J, r):
    """R (k x p), a = Q^T r (k,), null energy ||r - Q Q^T r||^2 (two projection passes), max |Q^T Q - I|."""
    Q, R = torch.linalg.qr(J, mode="reduced")
    a = Q.T @ r
    rp = r - Q @ a
    d = Q.T @ rp
    a = a + d
    rp = rp - Q @ d
    k = Q.shape[1]
    idx = torch.randperm(k, device=Q.device)[: min(k, 256)]
    defect = (
        (Q.T @ Q[:, idx] - torch.eye(k, dtype=Q.dtype, device=Q.device)[:, idx])
        .abs()
        .max()
        .item()
    )
    return R, a, rp.square().sum().item(), defect


def spectrum(R, a, dinv=None):
    """Eigenvalues (ascending, clamped at zero) of M = R diag(dinv) R^T and the energies (V^T a)^2."""
    Rw = R if dinv is None else R * dinv.sqrt().unsqueeze(0)
    M = Rw @ Rw.T
    del Rw
    M = 0.5 * (M + M.T)
    lam, V = torch.linalg.eigh(M)
    del M
    return lam.clamp_min(0.0), (V.T @ a) ** 2


def log_scores(lam_bar, c2, null, rate, n, ks):
    """log S(k) for every k in ks (tensor); null = energy carried by the exact zero eigenvalues."""
    pos = c2 > 0
    z = torch.log(c2[pos]).unsqueeze(1) - 2.0 * rate * lam_bar[pos].unsqueeze(
        1
    ) * ks.unsqueeze(0)
    if null > 0:
        z = torch.cat(
            [
                z,
                torch.full(
                    (1, ks.numel()), math.log(null), dtype=z.dtype, device=z.device
                ),
            ],
            dim=0,
        )
    return torch.logsumexp(z, 0) - math.log(n)


def initial_spectra(model, u0, y, target, eps, loss_div, chunk=256):
    """All initial-state quantities of one candidate. Uses the model weights, the training inputs and the target only."""
    with torch.no_grad():
        r = (model(u0, y) - target).reshape(-1)
    n = r.numel()
    J = jacobian(model, u0, y, chunk)
    assert J.shape[0] == n
    finite = bool(torch.isfinite(J).all() and torch.isfinite(r).all())
    g = (J.T @ r) / loss_div
    R, a, null, defect = thin_factor(J, r)
    shape = tuple(J.shape)
    del J
    lam, c2 = spectrum(R, a)
    dinv = 1.0 / (g.abs() + eps)
    lamA, c2A = spectrum(R, a, dinv)
    del R
    r_sq = r.square().sum().item()
    return dict(
        n=n,
        shape=shape,
        finite=finite
        and bool(
            torch.isfinite(lam).all()
            and torch.isfinite(lamA).all()
            and torch.isfinite(c2).all()
            and torch.isfinite(c2A).all()
        ),
        r=r,
        g=g,
        dinv=dinv,
        r_sq=r_sq,
        mse0=r_sq / n,
        null=null,
        q_orthogonality_defect=defect,
        lam_bar=lam / loss_div,
        c2=c2,
        lamA_bar=lamA / loss_div,
        c2A=c2A,
        energy_rel_error=abs(c2.sum().item() + null - r_sq) / r_sq,
        energy_rel_error_adam=abs(c2A.sum().item() + null - r_sq) / r_sq,
    )
