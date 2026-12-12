"""Unit tests for Proposition 1 guarantees (symplecticity, reversibility, mass conservation) and SNO symplecticity."""

import unittest
import torch

from sympfno.evaluation import check_mass_conservation_precision, check_sno_symplecticity
from sympfno.models import LSSOSplit


def _randomize_model(model: torch.nn.Module, seed: int = 0) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen) * 0.3)


class TestIntegratorsAndStructure(unittest.TestCase):
    def test_lsso_symplecticity_nls_and_sg(self) -> None:
        n_pts = 8
        eye = torch.eye(n_pts, dtype=torch.float64)
        zeros = torch.zeros(n_pts, n_pts, dtype=torch.float64)
        omega = torch.cat([torch.cat([zeros, eye], 1), torch.cat([-eye, zeros], 1)], 0)

        for system in ("nls", "sine_gordon"):
            model = LSSOSplit(system, dt=0.05, hidden=8, L=40.0).double().eval()
            _randomize_model(model, seed=1)
            torch.manual_seed(2)
            x0 = torch.randn(2 * n_pts, dtype=torch.float64) * 0.5

            def step_fn(x: torch.Tensor) -> torch.Tensor:
                q, p = model.step(x[:n_pts].unsqueeze(0), x[n_pts:].unsqueeze(0))
                return torch.cat([q.squeeze(0), p.squeeze(0)])

            jac = torch.autograd.functional.jacobian(step_fn, x0)
            symp_err = float((jac.T @ omega @ jac - omega).abs().max())
            self.assertLess(symp_err, 1e-11, f"LSSO {system} symplecticity error {symp_err}")

    def test_lsso_time_reversibility(self) -> None:
        for system in ("nls", "sine_gordon"):
            fwd = LSSOSplit(system, dt=0.05, hidden=8, L=40.0).double().eval()
            _randomize_model(fwd, seed=3)
            bwd = LSSOSplit(system, dt=-0.05, hidden=8, L=40.0).double().eval()
            bwd.load_state_dict(fwd.state_dict())

            torch.manual_seed(4)
            q0 = torch.randn(2, 16, dtype=torch.float64) * 0.4
            p0 = torch.randn(2, 16, dtype=torch.float64) * 0.4
            with torch.no_grad():
                q1, p1 = fwd.step(q0, p0)
                q2, p2 = bwd.step(q1, p1)
            err = float(max((q2 - q0).abs().max().item(), (p2 - p0).abs().max().item()))
            self.assertLess(err, 1e-12, f"LSSO {system} reversibility error {err}")

    def test_lsso_exact_mass_conservation_float64(self) -> None:
        model = LSSOSplit("nls", dt=0.01, hidden=16, L=40.0)
        _randomize_model(model, seed=7)
        torch.manual_seed(8)
        q0 = torch.randn(4, 32)
        p0 = torch.randn(4, 32)
        drifts = check_mass_conservation_precision(model, q0, p0, n_steps=100, device=torch.device("cpu"))
        self.assertLess(drifts["float64"], 1e-12)

    def test_sno_symplecticity_1d_and_2d(self) -> None:
        for nd, n_grid in ((1, 8), (2, 4)):
            err, move = check_sno_symplecticity(nd, n_grid=n_grid)
            self.assertLess(err, 1e-10)
            self.assertGreater(move, 1e-3)


if __name__ == "__main__":
    unittest.main()
