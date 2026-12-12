"""End-to-end smoke test of dataset generation, training, evaluation, and statistics."""

import tempfile
import unittest
import torch

from sympfno.config import build_run_config
from sympfno.evaluation import evaluate_rollout
from sympfno.statistics import aggregate_seed_table
from sympfno.training import generate_split, train_model, verify_split_conservation


class TestPipelineSmoke(unittest.TestCase):
    def test_check_profile_end_to_end_nls(self) -> None:
        cfg = build_run_config("check")
        cfg["steps_onestep"] = 6
        cfg["steps_unroll"] = 4
        cfg["eval_every"] = 5
        device = torch.device("cpu")

        with tempfile.TemporaryDirectory() as tmpdir:
            splits = {}
            for sp, n_tr, n_st, seed in (("train", 6, 20, 1), ("val", 3, 10, 2), ("test", 4, 20, 3)):
                q_np, p_np, fam = generate_split("nls", sp, n_tr, n_st, seed, cfg, tmpdir, resume=False)
                verify_split_conservation("nls", sp, q_np, p_np, cfg)
                splits[sp] = {"Q": torch.from_numpy(q_np), "P": torch.from_numpy(p_np), "fam": fam}

            evals = {}
            for name in ("lsso", "fno"):
                m, hist = train_model("nls", name, 0, cfg, splits, tmpdir, device, resume=False)
                self.assertGreater(len(hist), 0)
                ev = evaluate_rollout("nls", "test", f"{name}_s0", m, splits["test"], cfg, tmpdir, resume=False)
                self.assertTrue((ev["diverge_step"] == -1).all())
                evals[f"{name}_s0"] = ev

            table = aggregate_seed_table("nls", evals, ["lsso", "fno"], [0])
            self.assertIn("lsso", table)
            self.assertIn("fno", table)


if __name__ == "__main__":
    unittest.main()
