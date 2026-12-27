"""Residual-aware spectral prediction, using training data only."""

from itertools import combinations
import numpy as np


def spectrum(residual, jacobian, *, adam=False, mean=False, eps=1e-8):
    """Return eigenvalues and squared residual projections. J has one row per residual."""
    r = np.asarray(residual, dtype=float).ravel()
    j = np.asarray(jacobian, dtype=float)
    scale = len(r) if mean else 1
    if adam:
        g = j.T @ r / scale
        j = j / np.sqrt(np.abs(g) + eps)
    lam, v = np.linalg.eigh((j @ j.T) / scale)
    return np.maximum(lam, 0), (v.T @ r) ** 2


def log_score(lam, c2, t, n):
    """Log predicted MSE at time t. Keep null-space energy."""
    l, c = np.asarray(lam), np.asarray(c2)
    if t < 0 or n <= 0 or np.any(c < 0) or l.shape != c.shape:
        raise ValueError("Invalid time, normalization, or spectrum")
    pos = c > 0
    return np.logaddexp.reduce(np.log(c[pos]) - 2 * t * l[pos]) - np.log(n)


def select(scores):
    """Indices of all minimizing candidates."""
    a = np.asarray(scores)
    return np.flatnonzero(a == a.min())


def evaluate(scores, observed, size):
    """One seed. Rows are candidates and columns are rules. Return accuracy and mean error."""
    idx = np.array(list(combinations(range(len(scores)), size)))
    a, y = np.asarray(scores)[idx], np.asarray(observed)[idx, None]
    ties = a == a.min(axis=1, keepdims=True)
    weights = ties / ties.sum(axis=1, keepdims=True)
    hit = y == y.min(axis=1, keepdims=True)
    return np.stack([(weights * z).sum(axis=1).mean(axis=0) for z in (hit, y)], axis=1)
