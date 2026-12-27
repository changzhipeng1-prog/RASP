"""Optional PyTorch tests. No training or optimizer updates."""

import unittest
import torch
from experiments.networks import Operator, build_model, _mlp
from experiments.pools import TASKS, residual, jacobian
from rasp import elliptic, heat


class TestModels(unittest.TestCase):
    def test_scalar(self):
        m = _mlp(1, 4, 1, 2, 0).double()
        for task in TASKS:
            r = residual(m, task, n=8)
            J = jacobian(m, r)
            self.assertEqual(J.shape, (8, 33))
            self.assertTrue(torch.isfinite(torch.from_numpy(J)).all())
        self.assertEqual(residual(m, "sine_gordon", hard=True, n=8).numel(), 6)

    def test_fixed_forcing(self):
        # At zero output, all reaction terms vanish regardless of the coefficient.
        model = _mlp(1, 4, 1, 2, 0).double()
        for par in model.parameters():
            par.detach().zero_()
        for task in ("sine_gordon", "bratu", "cubic_helmholtz"):
            torch.testing.assert_close(
                residual(model, task, 0.5, n=8), residual(model, task, 1.5, n=8)
            )

    def test_operator(self):
        for h in (True, False):
            m = (
                Operator(
                    dict(model=dict(sensors=4, width=3, latent=2, depth=2)), 0
                ).double()
                if h
                else build_model(4, 3, 2, 2, 0, "cpu", torch.float64)
            )
            a, q, y = [
                torch.randn(*shape, dtype=torch.float64)
                for shape in [(3, 4), (2, 2 if h else 1), (3, 2)]
            ]
            r = (m(a, q) - y).flatten()
            J = torch.from_numpy(jacobian(m, r))
            if h:
                z, K, g = heat.op(m, (a, q, y))
                torch.testing.assert_close(g, J.T @ z / z.numel())
                torch.testing.assert_close(K(z, False), J @ (J.T @ z) / z.numel())
                torch.testing.assert_close(
                    K(z, True), J @ ((J.T @ z) / (g.abs() + 1e-8)) / z.numel()
                )
            else:
                torch.testing.assert_close(elliptic.jacobian(m, a, q), J)
