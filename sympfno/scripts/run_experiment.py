"""End-to-end experimental pipeline for LSSO and all comparison baselines."""

import argparse
import json
import os
import time
from typing import Any, Dict, List
import numpy as np
import torch

from sympfno.config import MODEL_LABELS, SYSTEM_LABELS, SYSTEM_REGISTRY, build_run_config, system_config
from sympfno.evaluation import (
    benchmark_reference_solver,
    check_mass_conservation_precision,
    data_spectral_band,
    evaluate_rollout,
    linear_stability_probe,
    recovered_physics_functions,
)
from sympfno.models import count_parameters, match_fno_to_lsso
from sympfno.statistics import aggregate_seed_table, export_table, format_mean_std, run_planned_comparisons
from sympfno.training import generate_split, split_specs_for_system, train_model, verify_split_conservation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LSSO / SympFNO experimental pipeline.")
    parser.add_argument("--profile", choices=["check", "paper"], default="check", help="Run profile (default: check).")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=None,
        choices=list(SYSTEM_REGISTRY.keys()),
        help="Subset of PDE systems to run (default: all five).",
    )
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (default: outputs/<profile>).")
    parser.add_argument("--no-resume", action="store_true", help="Retrain and recompute all artifacts from scratch.")
    parser.add_argument("--skip-stress", action="store_true", help="Skip long-horizon, OOD, and resolution stress splits.")
    args = parser.parse_args()

    cfg = build_run_config(args.profile)
    systems = args.systems or list(SYSTEM_REGISTRY.keys())
    out_dir = os.path.abspath(args.out_dir or os.path.join("outputs", args.profile))
    os.makedirs(out_dir, exist_ok=True)
    resume = not args.no_resume
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stages = {
        "long_horizon": not args.skip_stress,
        "ood": not args.skip_stress,
        "resolution": not args.skip_stress,
    }

    print(f"Profile={args.profile} | Device={device} | Systems={systems} | Output={out_dir}")

    # 1. Generate and verify datasets
    data: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sys_name in systems:
        data[sys_name] = {}
        for split_name, (n_traj, n_steps, seed, grid_n, ood) in split_specs_for_system(sys_name, cfg, stages).items():
            q_np, p_np, fam = generate_split(sys_name, split_name, n_traj, n_steps, seed, cfg, out_dir, grid_n, ood, resume)
            verify_split_conservation(sys_name, split_name, q_np, p_np, cfg)
            data[sys_name][split_name] = {
                "Q": torch.from_numpy(q_np).to(device),
                "P": torch.from_numpy(p_np).to(device),
                "fam": fam,
                "N": q_np.shape[-1],
            }
            print(f"  [{sys_name}/{split_name}] shape={q_np.shape} verified")

    # 2. Tune PI-FNO penalty weight and train models across seeds
    pi_best: Dict[str, float] = {}
    models: Dict[str, Dict[str, torch.nn.Module]] = {s: {} for s in systems}
    evals: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {s: {} for s in systems}
    timing: Dict[str, Dict[str, Any]] = {}
    seeds_by_sys: Dict[str, List[int]] = {}
    models_by_sys: Dict[str, List[str]] = {}

    for sys_name in systems:
        sys_models = list(SYSTEM_REGISTRY[sys_name]["models"])
        if sys_name in ("nls_gen", "sg2d") and sys_name not in cfg["sno"]["systems"] and "sno" in sys_models:
            sys_models.remove("sno")
        seeds = list(cfg["seeds"])
        seeds_by_sys[sys_name] = seeds
        models_by_sys[sys_name] = sys_models
        perm = np.random.default_rng(0).permutation(system_config(cfg, sys_name)["n_train"])

        if "pi_fno" in sys_models:
            scores = {}
            for weight in cfg["pi_weights"]:
                _, hist = train_model(
                    sys_name,
                    "pi_fno",
                    0,
                    cfg,
                    data[sys_name],
                    out_dir,
                    device,
                    perm,
                    overrides={"pi_weight": weight},
                    tag=f"pi_fno_w{weight}_s0",
                    resume=resume,
                )
                scores[weight] = min(h["val_score"] for h in hist)
            pi_best[sys_name] = min(scores, key=scores.get)
            print(f"  [{sys_name}] PI-FNO best lambda={pi_best[sys_name]} (scores={scores})")

        for seed in seeds:
            for m_name in sys_models:
                ov, tag = None, f"{m_name}_s{seed}"
                if m_name == "pi_fno":
                    ov = {"pi_weight": pi_best[sys_name]}
                    if seed == 0:
                        tag = f"pi_fno_w{pi_best[sys_name]}_s0"
                m, _ = train_model(
                    sys_name,
                    m_name,
                    seed,
                    cfg,
                    data[sys_name],
                    out_dir,
                    device,
                    perm,
                    overrides=ov,
                    tag=tag,
                    pi_best_weights=pi_best,
                    resume=resume,
                )
                models[sys_name][f"{m_name}_s{seed}"] = m

        timing[sys_name] = benchmark_reference_solver(sys_name, data[sys_name]["test"], cfg, device)
        evals[sys_name]["test"] = {}
        c_model, _ = train_model(sys_name, "classical", 0, cfg, data[sys_name], out_dir, device, resume=resume)
        evals[sys_name]["test"]["classical"] = evaluate_rollout(
            sys_name, "test", "classical", c_model, data[sys_name]["test"], cfg, out_dir, resume=resume
        )
        for tag, model in models[sys_name].items():
            evals[sys_name]["test"][tag] = evaluate_rollout(
                sys_name, "test", tag, model, data[sys_name]["test"], cfg, out_dir, resume=resume
            )

        table = aggregate_seed_table(
            sys_name,
            evals[sys_name]["test"],
            sys_models,
            seeds,
            solver_throughput=timing[sys_name]["solver_on_device"],
        )
        export_table(
            sys_name,
            table,
            "main_results",
            f"{SYSTEM_LABELS[sys_name]} test rollout results.",
            out_dir,
        )
        t_key = [k for k in next(iter(table.values())) if k.startswith("relL2@")][-1]
        print(f"\n--- {SYSTEM_LABELS[sys_name]} ({t_key}) ---")
        for m_name, row in table.items():
            print(f"  {MODEL_LABELS[m_name]:30s} relL2={format_mean_std(*row[t_key]):>18s} | E-drift={format_mean_std(*row['energy_drift@T']):>18s}")

        # Gauge-invariant physics recovery & linear stability diagnostics
        if SYSTEM_REGISTRY[sys_name]["dim"] == 1:
            worst_amp = {
                m_name: float(max(linear_stability_probe(sys_name, models[sys_name][f"{m_name}_s{s}"], cfg, device)["growth"].max() for s in seeds))
                for m_name in sys_models
            }
            with open(os.path.join(out_dir, sys_name, "results", "linear_stability.json"), "w", encoding="utf-8") as fh:
                json.dump(worst_amp, fh, indent=2)

        d_test = data[sys_name]["test"]
        t_len = d_test["Q"].shape[1] - 1
        idx = torch.arange(0, t_len + 1, max(1, t_len // 10), device=device)
        qs = d_test["Q"][:, idx].reshape(-1, *d_test["Q"].shape[2:])
        ps = d_test["P"][:, idx].reshape(-1, *d_test["P"].shape[2:])
        k_band = data_spectral_band(sys_name, qs, ps, cfg)
        k_grid = torch.linspace(0.0, k_band, 200, device=device)
        u_hi = float((qs ** 2 + ps ** 2).max()) if SYSTEM_REGISTRY[sys_name]["family"] == "nls" else float(qs.abs().max())
        u_grid = (
            torch.linspace(0.0, u_hi, 200, device=device)
            if SYSTEM_REGISTRY[sys_name]["family"] == "nls"
            else torch.linspace(-u_hi, u_hi, 300, device=device)
        )
        rec_summary = {}
        for m_name in [n for n in ("lsso", "library") if n in sys_models]:
            lw, tw, lf, tf = recovered_physics_functions(sys_name, models[sys_name][f"{m_name}_s{seeds[0]}"], k_grid, u_grid)
            rec_summary[m_name] = {
                "dispersion_rel_err": float(np.linalg.norm(lw - tw) / (np.linalg.norm(tw) + 1e-12)),
                "nonlinearity_rel_err": float(np.linalg.norm(lf - tf) / (np.linalg.norm(tf) + 1e-12)),
            }
        with open(os.path.join(out_dir, sys_name, "results", "learned_physics.json"), "w", encoding="utf-8") as fh:
            json.dump({"k_data_band": k_band, "seed0_recovery": rec_summary}, fh, indent=2)

        # Float64 mass conservation check for conservative NLS-family systems
        if SYSTEM_REGISTRY[sys_name]["family"] == "nls" and sys_name != "nls_damped":
            nb = min(8, d_test["Q"].shape[0])
            mass_chk = check_mass_conservation_precision(models[sys_name][f"lsso_s{seeds[0]}"], d_test["Q"][:nb, 0], d_test["P"][:nb, 0], t_len, device)
            with open(os.path.join(out_dir, sys_name, "results", "mass_precision.json"), "w", encoding="utf-8") as fh:
                json.dump(mass_chk, fh, indent=2)

    # 3. Statistical comparisons across planned family
    if len(systems) > 0:
        stats_summary = run_planned_comparisons(evals, seeds_by_sys, models_by_sys, out_dir)
        print(f"\nSaved statistical analysis ({stats_summary['n_tests']} tests) to {out_dir}")


if __name__ == "__main__":
    main()
