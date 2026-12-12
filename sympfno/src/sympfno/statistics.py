"""Statistical tests (exact rank permutation, Holm correction) and table aggregation."""

from itertools import combinations
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .config import MODEL_LABELS, SYSTEM_LABELS
from .systems import SYSDEF


def format_mean_std(mean: float, std: float) -> str:
    """Format mean +- std, displaying 'diverged' for non-finite values."""
    return "diverged" if not np.isfinite(mean) else f"{mean:.3g} +/- {std:.2g}"


def checkpoint_steps(horizon: int) -> List[int]:
    """Return evaluation step indices (20%, 50%, 100% of horizon)."""
    return sorted({max(1, horizon // 5), max(1, horizon // 2), horizon})


def summarize_eval_scalars(
    system: str, ev: Dict[str, np.ndarray], solver_throughput: Optional[float] = None
) -> Dict[str, float]:
    """Extract scalar summary metrics (medians across trajectories) from an evaluation dict."""
    horizon = ev["rel"].shape[0] - 1
    out: Dict[str, float] = {"one_step_skill": float(np.median(ev["one_step_skill"]))}
    for step in checkpoint_steps(horizon):
        out[f"relL2@{step}"] = float(np.median(ev["rel"][step]))
    out["energy_drift@T"] = float(np.median(ev["e_drift"][-1]))
    out[f"{SYSDEF[system]['inv2_name']}_drift@T"] = float(np.median(ev["i_drift"][-1]))
    out["diverged_%"] = float(100.0 * np.mean(ev["diverge_step"] >= 0))
    if solver_throughput is not None and solver_throughput > 0:
        out["speedup_vs_solver_same_device"] = float(ev["throughput"]) / float(solver_throughput)
    return out


def aggregate_seed_table(
    system: str,
    eval_split: Dict[str, Dict[str, np.ndarray]],
    model_names: Sequence[str],
    seeds: Sequence[int],
    solver_throughput: Optional[float] = None,
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """Aggregate per-seed trajectory medians into (mean, std) across seeds."""
    table: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for name in model_names:
        rows = [
            summarize_eval_scalars(system, eval_split[f"{name}_s{s}"], solver_throughput)
            for s in seeds
            if f"{name}_s{s}" in eval_split
        ]
        if not rows:
            continue
        t_key = [k for k in rows[0] if k.startswith("relL2@")][-1]
        with np.errstate(invalid="ignore"):
            table[name] = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in rows[0]}
        table[name]["worst_seed_relL2@T"] = (float(np.max([r[t_key] for r in rows])), 0.0)

    if "classical" in eval_split:
        row = summarize_eval_scalars(system, eval_split["classical"], solver_throughput)
        t_key = [k for k in row if k.startswith("relL2@")][-1]
        table["classical"] = {k: (v, 0.0) for k, v in row.items()}
        table["classical"]["worst_seed_relL2@T"] = (row[t_key], 0.0)
    return table


def export_table(
    system: str,
    table: Dict[str, Dict[str, Tuple[float, float]]],
    stem: str,
    caption: str,
    out_dir: str,
) -> None:
    """Write aggregated table in CSV, JSON, and LaTeX formats."""
    res_dir = os.path.join(out_dir, system, "results")
    os.makedirs(res_dir, exist_ok=True)
    keys = list(next(iter(table.values())).keys())

    with open(os.path.join(res_dir, f"{stem}.csv"), "w", encoding="utf-8") as fh:
        fh.write("model," + ",".join(f"{k}_mean,{k}_std" for k in keys) + "\n")
        for name, row in table.items():
            fh.write(MODEL_LABELS[name] + "," + ",".join(f"{row[k][0]},{row[k][1]}" for k in keys) + "\n")

    head = " & ".join(["Model"] + [k.replace("_", r"\_").replace("%", r"\%") for k in keys])
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(keys) + "}",
        r"\toprule",
        head + r" \\",
        r"\midrule",
    ]
    for name, row in table.items():
        cells = [format_mean_std(*row[k]).replace("+/-", r"$\pm$") for k in keys]
        tex_lines.append(" & ".join([MODEL_LABELS[name]] + cells) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    with open(os.path.join(res_dir, f"{stem}.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex_lines) + "\n")

    with open(os.path.join(res_dir, f"{stem}.json"), "w", encoding="utf-8") as fh:
        json.dump(table, fh, indent=2, default=float)


def exact_rank_test(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """Exact two-sided permutation test on average ranks (Mann-Whitney).

    Ties (including non-finite 'diverged' values represented as +inf) receive average ranks.
    Returns (exact_p_value, fraction_of_pairs_where_a_lt_b).
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    all_vals = np.concatenate([a_arr, b_arr])
    ranks = np.empty(len(all_vals), dtype=float)
    ranks[np.argsort(all_vals, kind="stable")] = np.arange(len(all_vals), dtype=float)
    for val in np.unique(all_vals):
        ranks[all_vals == val] = ranks[all_vals == val].mean()

    n_a = len(a_arr)
    obs_diff = abs(ranks[:n_a].mean() - ranks[n_a:].mean())
    hits = 0
    total = 0
    for idx in combinations(range(len(all_vals)), n_a):
        mask = np.zeros(len(all_vals), dtype=bool)
        mask[list(idx)] = True
        total += 1
        if abs(ranks[mask].mean() - ranks[~mask].mean()) >= obs_diff - 1e-12:
            hits += 1

    wins = sum((x < y) + 0.5 * (x == y) for x in a_arr for y in b_arr)
    return hits / total, wins / (len(a_arr) * len(b_arr))


def holm_adjust(pvals: Sequence[float]) -> np.ndarray:
    """Compute Holm step-down adjusted p-values preserving input order."""
    p_arr = np.asarray(pvals, dtype=float)
    m = len(p_arr)
    if m == 0:
        return p_arr
    order = np.argsort(p_arr, kind="stable")
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_arr[idx]))
        adj[idx] = running
    return adj


def run_planned_comparisons(
    evals: Dict[str, Dict[str, Dict[str, np.ndarray]]],
    seeds_by_system: Dict[str, Sequence[int]],
    models_by_system: Dict[str, Sequence[str]],
    out_dir: str,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Run exact seed-level rank comparisons and Holm-corrected primary LSSO vs FNO tests."""
    stats_rows: List[Dict[str, Any]] = []
    for system, splits in evals.items():
        seeds = seeds_by_system[system]
        models = models_by_system[system]
        if "lsso" not in models:
            continue
        for split_name in [sp for sp in ("test", "long", "ood") if sp in splits]:
            t_steps = splits[split_name][f"lsso_s{seeds[0]}"]["rel"].shape[0] - 1
            sc = {n: [summarize_eval_scalars(system, splits[split_name][f"{n}_s{s}"]) for s in seeds] for n in models}
            for other in [n for n in models if n != "lsso"]:
                for metric in (f"relL2@{t_steps}", "energy_drift@T"):
                    a_vals = [r[metric] for r in sc["lsso"]]
                    b_vals = [r[metric] for r in sc[other]]
                    p_val, wins = exact_rank_test(a_vals, b_vals)
                    stats_rows.append(
                        {
                            "system": system,
                            "split": split_name,
                            "metric": metric.replace(f"@{t_steps}", "@T"),
                            "other": other,
                            "lsso": float(np.median(a_vals)),
                            "other_value": float(np.median(b_vals)),
                            "p_value": p_val,
                            "lsso_better_pairs": wins,
                            "family": "supporting",
                            "holm_p": None,
                        }
                    )

    primary_families = {
        "accuracy": [("test", "relL2@T", "fno", s) for s in ["nls", "sine_gordon", "nls_gen", "nls_damped", "sg2d"]],
        "conservation": [("test", "energy_drift@T", "fno", s) for s in ["nls", "sine_gordon", "nls_gen", "sg2d"]],
    }
    primary_results: Dict[str, List[Dict[str, Any]]] = {}
    complete = True
    for fam, tests in primary_families.items():
        matched = []
        for split_name, metric, other, system in tests:
            hits = [
                r
                for r in stats_rows
                if (r["system"], r["split"], r["metric"], r["other"]) == (system, split_name, metric, other)
            ]
            if hits:
                matched.append(hits[0])
            else:
                complete = False
        adj_p = holm_adjust([r["p_value"] for r in matched])
        for row, hp in zip(matched, adj_p):
            row["family"] = fam
            row["holm_p"] = float(hp)
        primary_results[fam] = [
            {
                "system": r["system"],
                "system_label": SYSTEM_LABELS[r["system"]],
                "metric": r["metric"],
                "lsso": r["lsso"],
                "fno": r["other_value"],
                "p_value": r["p_value"],
                "holm_p": r["holm_p"],
                "significant": bool(r["holm_p"] <= alpha),
                "lsso_better": bool(r["lsso"] < r["other_value"]),
                "better_pairs": r["lsso_better_pairs"],
            }
            for r in matched
        ]

    with open(os.path.join(out_dir, "statistics.csv"), "w", encoding="utf-8") as fh:
        fh.write("family,system,split,metric,comparison,LSSO_median,other_median,p_value,holm_adjusted_p,fraction_of_seed_pairs_LSSO_better\n")
        for r in sorted(stats_rows, key=lambda x: x["family"] == "supporting"):
            fh.write(
                f"{r['family']},{r['system']},{r['split']},{r['metric']},{MODEL_LABELS[r['other']]},"
                f"{r['lsso']},{r['other_value']},{r['p_value']},{'' if r['holm_p'] is None else r['holm_p']},{r['lsso_better_pairs']}\n"
            )

    summary = {
        "alpha": alpha,
        "complete": complete,
        "results": primary_results,
        "n_tests": len(stats_rows),
    }
    with open(os.path.join(out_dir, "primary_tests.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    return summary
