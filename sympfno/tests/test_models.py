"""Unit tests for model parameter counts, forward shapes, resolution transfer, and DeepONet guards."""

import unittest
import torch

from sympfno.config import SYSTEM_REGISTRY, build_run_config
from sympfno.models import DeepONet, LSSOSplit, build_model, count_parameters


class TestModels(unittest.TestCase):
    def test_paper_parameter_counts(self) -> None:
        cfg = build_run_config("paper")
        expected = {
            ("nls", "lsso"): 8706,
            ("nls", "lh_verlet"): 4577,
            ("nls", "library"): 9,
            ("nls", "fno"): 1069762,
            ("nls", "deeponet"): 378242,
            ("nls", "fno_match_lsso"): 8602,
            ("nls", "fno_match_verlet"): 4506,
            ("nls", "sno"): 521094,
            ("sine_gordon", "lsso"): 13059,
            ("sine_gordon", "lh_verlet"): 4673,
            ("sine_gordon", "library"): 11,
            ("sine_gordon", "fno_match_lsso"): 13210,
            ("sg2d", "lsso"): 13059,
            ("sg2d", "fno"): 1330274,
            ("sg2d", "fno_match_lsso"): 12674,
        }
        for (system, name), count in expected.items():
            model = build_model(system, name, cfg)
            self.assertEqual(count_parameters(model), count, f"Param mismatch for {system}/{name}")

    def test_forward_shapes_and_resolution_transfer(self) -> None:
        cfg = build_run_config("check")
        for system, meta in SYSTEM_REGISTRY.items():
            nd = meta["dim"]
            n_train = cfg["sg2d"]["N"] if nd == 2 else cfg["N"]
            shape = (2, n_train, n_train) if nd == 2 else (2, n_train)
            q = torch.randn(*shape)
            p = torch.randn(*shape)
            for name in meta["models"]:
                model = build_model(system, name, cfg)
                qn, pn = model.step(q, p)
                self.assertEqual(qn.shape, shape)
                self.assertEqual(pn.shape, shape)
                self.assertTrue(torch.isfinite(qn).all() and torch.isfinite(pn).all())

        # Resolution transfer for LSSO and FNO1d
        for name in ("lsso", "fno"):
            m = build_model("nls", name, cfg)
            for n_alt in (32, 128):
                qa, pa = m.step(torch.randn(2, n_alt), torch.randn(2, n_alt))
                self.assertEqual(qa.shape, (2, n_alt))
                self.assertEqual(pa.shape, (2, n_alt))

        # DeepONet fixed-grid guard
        don = DeepONet(N=64, L=40.0, width=16, p_dim=8, harmonics=4)
        with self.assertRaises(ValueError):
            don.step(torch.randn(2, 32), torch.randn(2, 32))

    def test_lsso_hamiltonian_scalar_shape(self) -> None:
        for system, shape in (("nls", (2, 32)), ("sine_gordon", (2, 32)), ("sg2d", (2, 16, 16))):
            m = LSSOSplit(system, dt=0.01, hidden=8)
            h_val = m.H_fn(torch.randn(*shape), torch.randn(*shape))
            self.assertEqual(h_val.shape, (2,))


if __name__ == "__main__":
    unittest.main()
