"""Model evaluation, linear stability probes, gauge-free physics recovery, and conservation checks."""

import copy
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

from .config import SYSTEM_LABELS, SYSTEM_REGISTRY, make_fingerprint, model_dt, system_config
from .grids import make_grid, wavenumbers_1d, wavenumbers_2d
from .models import ClassicalSplit, SNO
from .systems import SYSDEF, make_physics, true_functions
from .training import relative_l2_error, rollout


def evaluate_rollout(
    system: str,
    split_name: str,
    tag: str,
    model: torch.nn.Module,
    split_data: Dict[str, Any],
    cfg: Dict[str, Any],
    out_dir: str,
    resume: bool = True,
    force_recompute: bool = False,
) -> Dict[str, np.ndarray]:
    """Roll out a model on a test split and compute accuracy, drift, divergence, and speed metrics."""
    res_dir = os.path.join(out_dir, system, "results")
    os.makedirs(res_dir, exist_ok=True)
    cache_file = os.path.join(res_dir, f"eval_{split_name}_{tag}.npz")
    fp = f"{getattr(model, '_fp', tag)}|{split_name}|{getattr(model, 'n_substeps', '')}"
    if resume and not force_recompute and os.path.exists(cache_file):
        cached = np.load(cache_file, allow_pickle=True)
        if str(cached["fingerprint"]) == fp:
            return {k: cached[k] for k in cached.files if k != "fingerprint"}

    ph = make_physics(system, cfg["L"])
    t_steps = split_data["Q"].shape[1] - 1
    q0, p0 = split_data["Q"][:, 0], split_data["P"][:, 0]
    if q0.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    qr, pr = rollout(model, q0, p0, t_steps)
    if q0.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-9)

    qt, pt = split_data["Q"].transpose(0, 1), split_data["P"].transpose(0, 1)
    rel = relative_l2_error(qr, pr, qt, pt)
    sc0 = ph.scale(qt[0], pt[0]).clamp_min(1e-8)
    e0 = ph.energy(qt[0], pt[0])
    i0 = ph.inv2(qt[0], pt[0])
    is0 = ph.inv2_scale(qt[0], pt[0]).clamp_min(1e-8)

    energies = torch.cat([ph.energy(qr[a : a + 200], pr[a : a + 200]) for a in range(0, t_steps + 1, 200)])
    inv2s = torch.cat([ph.inv2(qr[a : a + 200], pr[a : a + 200]) for a in range(0, t_steps + 1, 200)])
    e_drift = (energies - e0).abs() / sc0
    i_drift = (inv2s - i0).abs() / is0

    amp0 = torch.sqrt(qt[0] ** 2 + pt[0] ** 2).flatten(1).amax(-1)
    amp = torch.nan_to_num(torch.sqrt(qr ** 2 + pr ** 2), nan=float("inf")).flatten(2).amax(-1)
    bad = torch.cummax((~torch.isfinite(rel) | (amp > 50.0 * amp0)).int(), dim=0).values.bool()
    first_bad = torch.where(bad.any(0), bad.int().argmax(0), torch.full_like(amp0, -1, dtype=torch.long))

    inf_t = torch.tensor(float("inf"), device=rel.device)
    mask_inf = lambda x: torch.where(bad, inf_t, torch.nan_to_num(x, nan=float("inf")))

    true_move = torch.sqrt(((qt[1] - qt[0]) ** 2 + (pt[1] - pt[0]) ** 2).flatten(1).sum(-1)).clamp_min(1e-12)
    one_step = torch.sqrt(((qr[1] - qt[1]) ** 2 + (pr[1] - pt[1]) ** 2).flatten(1).sum(-1)) / true_move

    out: Dict[str, np.ndarray] = {
        "rel": mask_inf(rel).cpu().numpy(),
        "e_drift": mask_inf(e_drift).cpu().numpy(),
        "i_drift": mask_inf(i_drift).cpu().numpy(),
        "one_step_skill": torch.nan_to_num(one_step, nan=float("inf")).cpu().numpy(),
        "diverge_step": first_bad.cpu().numpy(),
        "throughput": np.array(q0.shape[0] * t_steps / elapsed),
    }

    if hasattr(model, "H_fn"):
        with torch.no_grad():
            hl = torch.cat([model.H_fn(qr[a : a + 25], pr[a : a + 25]) for a in range(0, t_steps + 1, 25)])
        out["learned_H_drift"] = mask_inf((hl - hl[0]).abs() / sc0).cpu().numpy()

    fam = split_data["fam"]
    disp = [int(np.argmax(fam == i)) for i in range(3) if (fam == i).any()]
    stride = max(1, t_steps // 250) if SYSTEM_REGISTRY[system]["dim"] == 1 else max(1, t_steps // 10)
    out.update(
        {
            "traj_Q": qr[::stride, disp].cpu().numpy(),
            "traj_P": pr[::stride, disp].cpu().numpy(),
            "disp_idx": np.array(disp),
            "stride": np.array(stride),
        }
    )
    np.savez_compressed(cache_file, fingerprint=fp, **out)
    return out


def benchmark_reference_solver(
    system: str, test_data: Dict[str, Any], cfg: Dict[str, Any], device: torch.device
) -> Dict[str, Any]:
    """Measure reference Strang solver throughput on both PyTorch device and CPU NumPy."""
    n_traj, t_steps = test_data["Q"].shape[0], test_data["Q"].shape[1] - 1
    ref = ClassicalSplit(system, model_dt(cfg), cfg["save_every"], L=cfg["L"]).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    rollout(ref, test_data["Q"][:, 0], test_data["P"][:, 0], t_steps)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dev_rate = n_traj * t_steps / max(time.perf_counter() - t0, 1e-9)

    q0_np = test_data["Q"][:, 0].detach().cpu().numpy()
    p0_np = test_data["P"][:, 0].detach().cpu().numpy()
    c = system_config(cfg, system)
    grid = make_grid(SYSTEM_REGISTRY[system]["dim"], c["L"], c["N"])
    t1 = time.perf_counter()
    SYSDEF[system]["simulate"](q0_np, p0_np, grid, cfg["solver_dt"], cfg["save_every"], t_steps)
    cpu_rate = n_traj * t_steps / max(time.perf_counter() - t1, 1e-9)
    return {"solver_on_device": dev_rate, "solver_numpy_cpu": cpu_rate, "device": str(device)}


@torch.no_grad()
def linear_stability_probe(
    system: str,
    model: torch.nn.Module,
    cfg: Dict[str, Any],
    device: torch.device,
    n_steps: int = 100,
    eps: float = 1e-3,
) -> Dict[str, Any]:
    """Measure plane-wave amplification around zero state and effective NLS dispersion omega(k)."""
    n_pts, L = cfg["N"], cfg["L"]
    dt = model_dt(cfg)
    x = torch.arange(n_pts, device=device) * (L / n_pts) - L / 2.0
    modes = torch.arange(0, n_pts // 2, device=device)
    kk = 2.0 * math.pi * modes / L
    family = SYSTEM_REGISTRY[system]["family"]

    if family == "nls":
        wave = eps * torch.exp(1j * kk[:, None] * x[None, :])
        qw, pw = wave.real.float(), wave.imag.float()
    else:
        qw, pw = eps * torch.cos(kk[:, None] * x[None, :]), torch.zeros(len(modes), n_pts, device=device)

    model.eval()
    aq, ap = qw.clone(), pw.clone()
    zq, zp = torch.zeros_like(qw), torch.zeros_like(pw)
    ph = make_physics(system, L)
    norms, omega, rows = [], None, torch.arange(len(modes), device=device)

    for step_idx in range(n_steps):
        aq, ap = model.step(aq, ap)
        zq, zp = model.step(zq, zp)
        dq, dp = aq - zq, ap - zp
        if step_idx == 0 and family == "nls":
            c0 = torch.fft.fft(torch.complex(qw, pw), dim=-1)[rows, modes]
            c1 = torch.fft.fft(torch.complex(dq, dp), dim=-1)[rows, modes]
            omega = (-torch.angle(c1 / c0) / dt).cpu().numpy()
        norms.append(ph.lin_norm(dq, dp))

    norms_t = torch.stack(norms)
    n0 = ph.lin_norm(qw, pw)
    tail = max(1, n_steps // 4)
    growth = (norms_t[-tail:].amax(0) / torch.maximum(norms_t[:tail].amax(0), n0)) ** (1.0 / (2.0 * (n_steps - tail)))
    return {"k": kk.cpu().numpy(), "growth": torch.nan_to_num(growth, nan=float("inf")).cpu().numpy(), "omega": omega}


def data_spectral_band(system: str, qs: torch.Tensor, ps: torch.Tensor, cfg: Dict[str, Any]) -> float:
    """Return wavenumber enclosing 99.9% of the test data's spectral energy."""
    c = system_config(cfg, system)
    nd = SYSTEM_REGISTRY[system]["dim"]
    dims = tuple(range(-nd, 0))
    if nd == 2:
        kabs = wavenumbers_2d(c["N"], c["L"], qs.device)[2].flatten()
    else:
        kabs = wavenumbers_1d(c["N"], c["L"], qs.device).abs().flatten()

    if SYSTEM_REGISTRY[system]["family"] == "nls":
        spec = torch.fft.fft(torch.complex(qs, ps), dim=-1).abs() ** 2
    else:
        spec = torch.fft.fftn(ps, dim=dims).abs() ** 2 + (1.0 + kabs.view(qs.shape[1:]) ** 2) * torch.fft.fftn(qs, dim=dims).abs() ** 2
    spec_sum = spec.reshape(spec.shape[0], -1).sum(0)
    order = torch.argsort(kabs)
    cum = torch.cumsum(spec_sum[order], 0) / spec_sum.sum()
    idx = min(int(torch.searchsorted(cum, torch.tensor(0.999, device=qs.device))), len(order) - 1)
    return float(kabs[order][idx])


def recovered_physics_functions(
    system: str, model: torch.nn.Module, k: torch.Tensor, u: torch.Tensor
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compare learned dispersion and nonlinearity against ground truth up to gauge freedom."""
    tf = true_functions(system)
    with torch.no_grad():
        if SYSTEM_REGISTRY[system]["family"] == "nls":
            return (
                (model.omega_net(k) - model.omega_net(k[:1])).cpu().numpy(),
                (tf["omega"](k) - tf["omega"](k[:1])).cpu().numpy(),
                (model.phi_net(u) - model.phi_net(u[:1])).cpu().numpy(),
                (tf["phi"](u) - tf["phi"](u[:1])).cpu().numpy(),
            )
        eps = torch.tensor([1e-3], device=u.device, dtype=u.dtype)
        f_prime0 = (model.force_net(eps) - model.force_net(-eps)) / 2e-3
        zero = torch.zeros(1, device=u.device, dtype=u.dtype)
        return (
            (model.alpha(k) * (model.beta(k) + f_prime0)).cpu().numpy(),
            (1.0 + k ** 2).cpu().numpy(),
            (model.force_net(u) - model.force_net(zero) - f_prime0 * u).cpu().numpy(),
            (torch.sin(u) - u).cpu().numpy(),
        )


def check_mass_conservation_precision(
    model: torch.nn.Module, q0: torch.Tensor, p0: torch.Tensor, n_steps: int, device: torch.device
) -> Dict[str, float]:
    """Check discrete mass drift in both float32 and float64 over n_steps."""
    results: Dict[str, float] = {}
    for dtype, label in ((torch.float32, "float32"), (torch.float64, "float64")):
        m = copy.deepcopy(model).to(device=device, dtype=dtype).eval()
        q = q0.to(device=device, dtype=dtype)
        p = p0.to(device=device, dtype=dtype)
        m0 = (q ** 2 + p ** 2).sum(-1)
        with torch.no_grad():
            for _ in range(n_steps):
                q, p = m.step(q, p)
        drift = float(((q ** 2 + p ** 2).sum(-1) / m0 - 1.0).abs().max())
        results[label] = drift
    return results


def check_sno_symplecticity(nd: int, n_grid: int = 8, L: float = 40.0) -> Tuple[float, float]:
    """Verify max |J^T Omega J - Omega| for the SNO one-step map in float64."""
    torch.manual_seed(0)
    sysname = "sg2d" if nd == 2 else "nls"
    model = SNO(sysname, blocks=2, width=3, modes=3, hidden=5, L=L).double().train()
    for energy_mod in list(model.Ep) + list(model.Eq):
        with torch.no_grad():
            energy_mod.phi[-1].weight.normal_(0.0, 0.5)
            energy_mod.phi[-1].bias.normal_(0.0, 0.5)

    shape = (n_grid,) * nd
    n_tot = n_grid ** nd
    x0 = torch.randn(2 * n_tot, dtype=torch.float64) * 0.5

    def step_flat(x: torch.Tensor) -> torch.Tensor:
        q, p = model.step(x[:n_tot].view(1, *shape), x[n_tot:].view(1, *shape))
        return torch.cat([q.reshape(-1), p.reshape(-1)])

    jac = torch.autograd.functional.jacobian(step_flat, x0)
    eye = torch.eye(n_tot, dtype=torch.float64)
    zeros = torch.zeros(n_tot, n_tot, dtype=torch.float64)
    omega = torch.cat([torch.cat([zeros, eye], 1), torch.cat([-eye, zeros], 1)], 0)
    symp_err = float((jac.T @ omega @ jac - omega).abs().max())
    move = float((jac - torch.eye(2 * n_tot, dtype=torch.float64)).abs().max())
    return symp_err, move
