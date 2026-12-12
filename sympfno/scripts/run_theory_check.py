"""Verify exact discrete mass conservation for NLS-type LSSO models in float32 vs float64."""

import argparse
import numpy as np
import torch

from sympfno.config import build_run_config, model_dt
from sympfno.evaluation import check_mass_conservation_precision
from sympfno.grids import Grid1D
from sympfno.models import LSSOSplit
from sympfno.systems import nls_initial_conditions


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify discrete mass conservation in float32 vs float64.")
    parser.add_argument("--steps", type=int, default=500, help="Number of rollout steps (default: 500).")
    parser.add_argument("--n-traj", type=int, default=8, help="Number of test initial conditions.")
    args = parser.parse_args()

    cfg = build_run_config("paper")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grid = Grid1D(cfg["L"], cfg["N"])
    q0_np, p0_np, _ = nls_initial_conditions(grid, args.n_traj, np.random.default_rng(3), ood=False)
    q0 = torch.from_numpy(q0_np)
    p0 = torch.from_numpy(p0_np)

    for system in ("nls", "nls_gen"):
        print(f"=== {system} ({args.n_traj} trajectories, {args.steps} steps) ===")
        for label, kind, randomize in (
            ("LSSO (zero-init)", "mlp", False),
            ("LSSO (random weights)", "mlp", True),
            ("Library split-step (random weights)", "poly", True),
        ):
            model = LSSOSplit(system, model_dt(cfg), cfg["sym_hidden"], kind=kind, L=cfg["L"])
            if randomize:
                gen = torch.Generator().manual_seed(0)
                with torch.no_grad():
                    for param in model.parameters():
                        param.copy_(torch.randn(param.shape, generator=gen) * 0.3)
            drifts = check_mass_conservation_precision(model, q0, p0, args.steps, device)
            print(f"  {label:38s} | float32={drifts['float32']:.2e} | float64={drifts['float64']:.2e}")
            assert drifts["float64"] < 1e-12, f"Expected float64 mass conservation, got {drifts['float64']}"


if __name__ == "__main__":
    main()
