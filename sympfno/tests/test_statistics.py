"""Unit tests for statistical tests, Holm adjustment, and gauge-invariant physics recovery."""

import unittest
import numpy as np
import torch

from sympfno.evaluation import recovered_physics_functions
from sympfno.models import LSSOSplit
from sympfno.statistics import exact_rank_test, holm_adjust


class TestStatisticsAndRecovery(unittest.TestCase):
    def test_exact_rank_test_and_ties(self) -> None:
        # 5 vs 5 non-overlapping samples yields smallest attainable two-sided p = 2 / C(10, 5) = 2 / 252
        p, wins = exact_rank_test([0.01, 0.02, 0.03, 0.04, 0.05], [0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertAlmostEqual(p, 2.0 / 252.0, places=10)
        self.assertEqual(wins, 1.0)

        # Identical values (including inf) yield p = 1.0 and wins = 0.5
        p_tie, wins_tie = exact_rank_test([float("inf"), 1.0, 2.0], [float("inf"), 1.0, 2.0])
        self.assertAlmostEqual(p_tie, 1.0, places=10)
        self.assertAlmostEqual(wins_tie, 0.5, places=10)

    def test_holm_adjust(self) -> None:
        adj = holm_adjust([0.01, 0.04, 0.03])
        # Sorted: 0.01 (*3 = 0.03), 0.03 (*2 = 0.06), 0.04 (*1 = 0.04 -> monotone max 0.06)
        np.testing.assert_allclose(adj, [0.03, 0.06, 0.06], atol=1e-12)

    def test_gauge_invariant_recovery_nls(self) -> None:
        m1 = LSSOSplit("nls", dt=0.01, hidden=8)
        m2 = LSSOSplit("nls", dt=0.01, hidden=8)
        m2.load_state_dict(m1.state_dict())
        with torch.no_grad():
            m2.omega_net.net[-1].bias.add_(3.5)
            m2.phi_net.net[-1].bias.sub_(1.2)
        k = torch.linspace(0.0, 5.0, 50)
        u = torch.linspace(0.0, 3.0, 50)
        lw1, _, lf1, _ = recovered_physics_functions("nls", m1, k, u)
        lw2, _, lf2, _ = recovered_physics_functions("nls", m2, k, u)
        np.testing.assert_allclose(lw1, lw2, atol=1e-5)
        np.testing.assert_allclose(lf1, lf2, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
