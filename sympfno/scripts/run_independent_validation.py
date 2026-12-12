"""Run standalone independent Lawson IFRK4 validation against Strang reference data."""

import argparse
import json
import os
from sympfno.validation import validate_nls_family_independent


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate generalised and damped NLS reference solvers via Lawson IFRK4.")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke validation (6 trajectories, 50 steps).")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON path to save results.")
    args = parser.parse_args()

    results = validate_nls_family_independent(quick=args.quick)
    print(f"Positive control (exact moving NLS soliton): rel L2 error = {results['positive_control_exact_soliton']:.2e}")
    for sys_name in ("nls_gen", "nls_damped"):
        entry = results[sys_name]
        t_key = f"t{entry['t_steps']}"
        diff_med, diff_max = entry["dataset_vs_ifrk4"][t_key]
        bound = entry["bound"]
        status = "PASS" if bound < 1e-4 else ("WARN" if bound < 1e-3 else "FAIL")
        print(
            f"{sys_name:11s} {status} | median={diff_med:.2e}, max={diff_max:.2e} | "
            f"upper bound={bound:.2e} | families max={entry['family_max_at_T']}"
        )
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
