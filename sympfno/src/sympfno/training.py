"""Dataset generation, two-phase model training, and rollout helpers."""

import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from .config import DAMPING_GAMMA, SYSTEM_REGISTRY, make_fingerprint, model_dt, system_config
from .grids import make_grid
from .models import build_model
from .systems import SYSDEF, make_physics


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch PRNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _artifact_path(out_dir: str, system: str, *parts: str) -> str:
    p = os.path.join(out_dir, system, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def generate_split(
    system: str,
    split_name: str,
    n_traj: int,
    n_saves: int,
    seed: int,
    cfg: Dict[str, Any],
    out_dir: str,
    grid_n: Optional[int] = None,
    ood: bool = False,
    resume: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (or load cached) reference PDE trajectories for a dataset split."""
    c = system_config(cfg, system)
    n_pts = grid_n or c["N"]
    grid = make_grid(SYSTEM_REGISTRY[system]["dim"], c["L"], n_pts)
    meta = SYSDEF[system]
    cache_file = _artifact_path(out_dir, system, "data", f"{split_name}.npz")
    fp = make_fingerprint(cfg, system=system, split=split_name, n=n_traj, n_saves=n_saves, seed=seed, N=n_pts, ood=ood)

    if resume and os.path.exists(cache_file):
        cached = np.load(cache_file)
        if str(cached["fingerprint"]) == fp:
            return cached["Q"], cached["P"], cached["family"]

    q0, p0, fam = meta["ics"](grid, n_traj, np.random.default_rng(seed), ood)
    q_traj, p_traj = meta["simulate"](q0, p0, grid, cfg["solver_dt"], cfg["save_every"], n_saves)
    q_traj = np.ascontiguousarray(np.moveaxis(q_traj, 0, 1))
    p_traj = np.ascontiguousarray(np.moveaxis(p_traj, 0, 1))
    np.savez(cache_file, Q=q_traj, P=p_traj, family=fam, fingerprint=fp)
    return q_traj, p_traj, fam


def split_specs_for_system(system: str, cfg: Dict[str, Any], stages: Dict[str, bool]) -> Dict[str, Tuple[int, int, int, Optional[int], bool]]:
    """Return split definitions (n_traj, n_steps, seed, grid_override, ood) for a system."""
    c = system_config(cfg, system)
    specs: Dict[str, Tuple[int, int, int, Optional[int], bool]] = {
        "train": (c["n_train"], c["train_traj_steps"], 1, None, False),
        "val": (c["n_val"], c["val_T"], 2, None, False),
        "test": (c["n_test"], c["eval_T"], 3, None, False),
    }
    if SYSTEM_REGISTRY[system]["stress"]:
        if stages.get("long_horizon", False):
            specs["long"] = (c["n_long"], c["long_T"], 4, None, False)
        if stages.get("ood", False):
            specs["ood"] = (c["n_ood"], c["eval_T"], 5, None, True)
        if stages.get("resolution", False):
            for n_alt in c["res_N"]:
                specs[f"res{n_alt}"] = (c["n_test"], c["eval_T"], 3, n_alt, False)
    return specs


def verify_split_conservation(system: str, split_name: str, q: np.ndarray, p: np.ndarray, cfg: Dict[str, Any]) -> None:
    """Verify generated ground-truth trajectories satisfy conservative or damped invariants."""
    meta = SYSDEF[system]
    grid = make_grid(meta["dim"], cfg["L"], q.shape[-1])
    inv2 = meta["inv2"](q, p, grid)
    inv2_0 = meta["inv2"](q[:, :1], p[:, :1], grid)
    i_drift = float(np.max(np.abs(inv2 - inv2_0) / meta["inv2_scale"](q[:, :1], p[:, :1], grid)))
    if not (np.isfinite(q).all() and np.isfinite(p).all()):
        raise RuntimeError(f"{system}/{split_name}: non-finite values in generated dataset.")
    if meta["conservative"]:
        e_drift = float(np.max(np.abs(meta["energy"](q, p, grid) - meta["energy"](q[:, :1], p[:, :1], grid)) / meta["scale"](q[:, :1], p[:, :1], grid)))
        if split_name in ("train", "val", "test"):
            i_tol = 1e-2 if meta["inv2_name"] == "momentum" else 1e-3
            if e_drift >= 1e-3 or i_drift >= i_tol:
                raise RuntimeError(f"{system}/{split_name}: drift too large (E={e_drift:.2e}, I={i_drift:.2e}).")
    else:
        dt = model_dt(cfg)
        law = np.exp(-2.0 * DAMPING_GAMMA * dt * np.arange(q.shape[1]))
        m_err = float(np.max(np.abs(inv2 / inv2_0 - law[None, :])))
        if m_err >= 1e-4:
            raise RuntimeError(f"{system}/{split_name}: damped mass-decay error {m_err:.2e}.")


def physics_penalty(physics_mod: Any, q0: torch.Tensor, p0: torch.Tensor, q1: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
    """Soft one-step invariant penalty used by PI-FNO."""
    de = (physics_mod.energy(q1, p1) - physics_mod.energy(q0, p0)) / physics_mod.scale(q0, p0).clamp_min(1e-6)
    di = (physics_mod.inv2(q1, p1) - physics_mod.inv2(q0, p0)) / physics_mod.inv2_scale(q0, p0).clamp_min(1e-6)
    return (de ** 2).mean() + (di ** 2).mean()


def step_loss(
    physics_mod: Any, model: torch.nn.Module, q: torch.Tensor, p: torch.Tensor, qt: torch.Tensor, pt: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One-step MSE loss with optional PI-FNO physics penalty."""
    qp, pp = model.step(q, p)
    loss = F.mse_loss(qp, qt) + F.mse_loss(pp, pt)
    if getattr(model, "penalty_weight", 0.0) > 0.0:
        loss = loss + model.penalty_weight * physics_penalty(physics_mod, q, p, qp, pp)
    return loss, qp, pp


def unroll_loss(physics_mod: Any, model: torch.nn.Module, qs: torch.Tensor, ps: torch.Tensor) -> torch.Tensor:
    """Multi-step autoregressive unrolled MSE loss over a trajectory window."""
    q, p = qs[:, 0], ps[:, 0]
    total = torch.zeros((), device=q.device, dtype=q.dtype)
    horizon = qs.shape[1] - 1
    for step_idx in range(1, horizon + 1):
        loss, q, p = step_loss(physics_mod, model, q, p, qs[:, step_idx], ps[:, step_idx])
        total = total + loss
    return total / horizon


@torch.no_grad()
def rollout(model: torch.nn.Module, q0: torch.Tensor, p0: torch.Tensor, n_steps: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Autoregressively roll out (Q, P) for n_steps; divergent samples remain NaN thereafter."""
    model.eval()
    qs, ps = [q0], [p0]
    q, p = q0, p0
    for _ in range(n_steps):
        q, p = model.step(q, p)
        bad = ~(torch.isfinite(q).flatten(1).all(-1) & torch.isfinite(p).flatten(1).all(-1))
        if bad.any():
            nan_fill = torch.full_like(q, float("nan"))
            mask = bad.view(-1, *([1] * (q.dim() - 1)))
            q = torch.where(mask, nan_fill, q)
            p = torch.where(mask, nan_fill, p)
        qs.append(q)
        ps.append(p)
    return torch.stack(qs), torch.stack(ps)


def relative_l2_error(qp: torch.Tensor, pp: torch.Tensor, qt: torch.Tensor, pt: torch.Tensor) -> torch.Tensor:
    """Relative L2 field error over (T, B, *space) -> (T, B)."""
    num = torch.sqrt(((qp - qt) ** 2 + (pp - pt) ** 2).flatten(2).sum(-1))
    denom = torch.sqrt((qt ** 2 + pt ** 2).flatten(2).sum(-1)).clamp_min(1e-8)
    return num / denom


def validation_score(model: torch.nn.Module, val_data: Dict[str, Any], val_steps: int) -> float:
    """Mean validation rollout relative L2 error with non-finite values capped at 10."""
    qr, pr = rollout(model, val_data["Q"][:, 0], val_data["P"][:, 0], val_steps)
    rel = relative_l2_error(qr, pr, val_data["Q"].transpose(0, 1), val_data["P"].transpose(0, 1))[1:]
    return float(torch.nan_to_num(rel, nan=10.0, posinf=10.0).clamp(max=10.0).mean().item())


def train_model(
    system: str,
    name: str,
    seed: int,
    cfg: Dict[str, Any],
    data_splits: Dict[str, Dict[str, Any]],
    out_dir: str,
    device: torch.device,
    perm_indices: Optional[np.ndarray] = None,
    overrides: Optional[Dict[str, Any]] = None,
    tag: Optional[str] = None,
    n_subset: Optional[int] = None,
    pi_best_weights: Optional[Dict[str, float]] = None,
    resume: bool = True,
) -> Tuple[torch.nn.Module, List[Dict[str, Any]]]:
    """Train a model with one-step pretraining followed by unrolled fine-tuning."""
    tag = tag or (f"{name}_s{seed}" if n_subset is None else f"{name}_n{n_subset}_s{seed}")
    if name == "classical":
        model = build_model(system, name, cfg, overrides, pi_best_weights).to(device)
        model._fp = "classical"  # type: ignore[attr-defined]
        return model, []

    ckpt_path = _artifact_path(out_dir, system, "checkpoints", f"{tag}.pt")
    hist_path = _artifact_path(out_dir, system, "histories", f"{tag}.json")
    fp = make_fingerprint(cfg, system=system, model=name, seed=seed, overrides=overrides or {}, n_subset=n_subset)

    if resume and os.path.exists(ckpt_path):
        saved = torch.load(ckpt_path, map_location=device)
        if saved.get("fingerprint") == fp:
            model = build_model(system, name, cfg, overrides, pi_best_weights).to(device)
            model.load_state_dict(saved["state"])
            model.eval()
            model._fp = fp  # type: ignore[attr-defined]
            with open(hist_path, "r", encoding="utf-8") as fh:
                return model, json.load(fh)

    set_seed(seed)
    c = system_config(cfg, system)
    if overrides:
        c.update(overrides)
    model = build_model(system, name, cfg, overrides, pi_best_weights).to(device)
    physics_mod = make_physics(system, c["L"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=1e-6)
    total_steps = c["steps_onestep"] + c["steps_unroll"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=c["lr"] * 0.01)

    train_data = data_splits["train"]
    val_data = data_splits["val"]
    t_train = train_data["Q"].shape[1] - 1
    if n_subset is not None:
        if perm_indices is None:
            perm_indices = np.random.default_rng(0).permutation(train_data["Q"].shape[0])
        pool = torch.as_tensor(perm_indices[:n_subset], device=device)
    else:
        pool = torch.arange(train_data["Q"].shape[0], device=device)

    u_len = c["unroll_len"]
    batch_size = c["batch_size"]
    only_unroll = c.get("select_phase") == "unroll"
    best_val = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, Any]] = []
    run_losses: List[float] = []
    skipped = 0
    t_start = time.time()

    for it in range(total_steps):
        model.train()
        batch_idx = pool[torch.randint(len(pool), (batch_size,), device=device)]
        if it < c["steps_onestep"]:
            t_idx = torch.randint(t_train, (batch_size,), device=device)
            loss, _, _ = step_loss(
                physics_mod,
                model,
                train_data["Q"][batch_idx, t_idx],
                train_data["P"][batch_idx, t_idx],
                train_data["Q"][batch_idx, t_idx + 1],
                train_data["P"][batch_idx, t_idx + 1],
            )
        else:
            t0 = torch.randint(t_train - u_len + 1, (batch_size,), device=device)[:, None]
            win = t0 + torch.arange(u_len + 1, device=device)[None, :]
            loss = unroll_loss(physics_mod, model, train_data["Q"][batch_idx[:, None], win], train_data["P"][batch_idx[:, None], win])

        optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            skipped += 1
            scheduler.step()
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        run_losses.append(float(loss.item()))

        if (it + 1) % c["eval_every"] == 0 or it == total_steps - 1:
            score = validation_score(model, val_data, c["val_T"])
            history.append(
                {
                    "iteration": it + 1,
                    "train_loss": float(np.mean(run_losses)) if run_losses else None,
                    "val_score": score,
                    "phase": "one-step" if it < c["steps_onestep"] else "unroll",
                    "elapsed_s": time.time() - t_start,
                }
            )
            run_losses = []
            if score < best_val and (not only_unroll or it >= c["steps_onestep"]):
                best_val = score
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    model._fp = fp  # type: ignore[attr-defined]
    torch.save({"state": model.state_dict(), "fingerprint": fp, "best": best_val, "skipped": skipped}, ckpt_path)
    with open(hist_path, "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2, default=float)
    return model, history
