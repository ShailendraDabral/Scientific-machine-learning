"""Independent Lawson integrating-factor RK4 (IFRK4) solver for reference data validation."""

from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from .config import DAMPING_GAMMA, GEN_NLS_PARAMS


def wavenumbers_box(n: int, box_length: float) -> np.ndarray:
    """Return physical FFT wavenumbers for a periodic box of length L."""
    return 2.0 * np.pi * np.fft.fftfreq(n, d=box_length / n)


def ifrk4_nls(
    psi0: np.ndarray,
    omega: Callable[[np.ndarray], np.ndarray],
    phi: Callable[[np.ndarray], np.ndarray],
    gamma: float,
    dt: float,
    steps_per_save: int,
    n_saves: int,
    box_length: float = 40.0,
) -> np.ndarray:
    """Solve i psi_t = omega(-i d/dx) psi + phi(|psi|^2) psi - i gamma psi via 4th-order Lawson IFRK4."""
    n = psi0.shape[-1]
    k = wavenumbers_box(n, box_length)
    lin_op = -1j * omega(k) - gamma
    exp_full = np.exp(lin_op * dt)
    exp_half = np.exp(lin_op * (dt / 2.0))

    def nonlinear_hat(v_hat: np.ndarray) -> np.ndarray:
        psi = np.fft.ifft(v_hat, axis=-1)
        return np.fft.fft(-1j * phi(np.abs(psi) ** 2) * psi, axis=-1)

    v = np.fft.fft(psi0.astype(np.complex128), axis=-1)
    out = np.empty((psi0.shape[0], n_saves + 1, n), dtype=np.complex128)
    out[:, 0] = psi0
    for save_idx in range(1, n_saves + 1):
        for _ in range(steps_per_save):
            k1 = dt * nonlinear_hat(v)
            k2 = dt * nonlinear_hat(exp_half * (v + k1 / 2.0))
            k3 = dt * nonlinear_hat(exp_half * v + k2 / 2.0)
            k4 = dt * nonlinear_hat(exp_full * v + exp_half * k3)
            v = exp_full * v + (exp_full * k1 + 2.0 * exp_half * (k2 + k3) + k4) / 6.0
        out[:, save_idx] = np.fft.ifft(v, axis=-1)
    return out


def resample_spectral(psi: np.ndarray, target_n: int) -> np.ndarray:
    """Fourier-interpolate a 1D complex field onto a target grid size target_n."""
    n = psi.shape[-1]
    if target_n == n:
        return psi
    half = n // 2
    ph = np.fft.fft(psi, axis=-1)
    out = np.zeros(psi.shape[:-1] + (target_n,), dtype=np.complex128)
    if target_n > n:
        out[..., :half] = ph[..., :half]
        out[..., -half:] = ph[..., -half:]
        out[..., half] = ph[..., half] / 2.0
        out[..., target_n - half] = ph[..., half] / 2.0
    else:
        h2 = target_n // 2
        out[..., :h2] = ph[..., :h2]
        out[..., -h2:] = ph[..., -h2:]
    return np.fft.ifft(out, axis=-1) * (target_n / n)


def restrict_spectral(psi_fine: np.ndarray, coarse_n: int) -> np.ndarray:
    """Fourier-restrict a fine-grid complex field onto coarse_n points."""
    fine_n = psi_fine.shape[-1]
    half = coarse_n // 2
    ph = np.fft.fft(psi_fine, axis=-1) / (fine_n / coarse_n)
    out = np.zeros(psi_fine.shape[:-1] + (coarse_n,), dtype=np.complex128)
    out[..., :half] = ph[..., :half]
    out[..., -half:] = ph[..., -half:]
    out[..., half] = ph[..., half] + ph[..., fine_n - half]
    return np.fft.ifft(out, axis=-1)


def strang_reference(
    psi0: np.ndarray,
    omega: Callable[[np.ndarray], np.ndarray],
    phi: Callable[[np.ndarray], np.ndarray],
    gamma: float,
    dt: float,
    steps_per_save: int,
    n_saves: int,
    box_length: float = 40.0,
) -> np.ndarray:
    """Double-precision Strang split-step solver matching the dataset generator."""
    k = wavenumbers_box(psi0.shape[-1], box_length)
    lin = np.exp(-1j * omega(k) * dt - gamma * dt)
    psi = psi0.astype(np.complex128).copy()
    out = np.empty((psi.shape[0], n_saves + 1, psi.shape[-1]), dtype=np.complex128)
    out[:, 0] = psi
    for save_idx in range(1, n_saves + 1):
        for _ in range(steps_per_save):
            psi = psi * np.exp(-0.5j * dt * phi(np.abs(psi) ** 2))
            psi = np.fft.ifft(np.fft.fft(psi, axis=-1) * lin, axis=-1)
            psi = psi * np.exp(-0.5j * dt * phi(np.abs(psi) ** 2))
        out[:, save_idx] = psi
    return out


def trajectory_rel_l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Relative L2 error per trajectory and save step."""
    return np.sqrt((np.abs(a - b) ** 2).sum(-1)) / np.sqrt((np.abs(b) ** 2).sum(-1))


def validate_nls_family_independent(
    quick: bool = False,
    L: float = 40.0,
    N: int = 256,
) -> Dict[str, object]:
    """Cross-check Strang reference trajectories against Lawson IFRK4 for nls_gen and nls_damped."""
    from .grids import Grid1D
    from .systems import nls_initial_conditions

    n_traj = 6 if quick else 64
    t_steps = 50 if quick else 500
    dt_model, solver_dt, save_every = 0.01, 1e-3, 10
    grid = Grid1D(L, N)
    q0, p0, fam = nls_initial_conditions(grid, n_traj, np.random.default_rng(3), ood=False)
    psi0 = q0 + 1j * p0
    checkpoints = [t_steps // 5, t_steps // 2, t_steps]

    def summary_stats(a: np.ndarray, b: np.ndarray) -> Dict[str, Tuple[float, float]]:
        r = trajectory_rel_l2(a, b)
        return {f"t{c}": (float(np.median(r[:, c])), float(r[:, c].max())) for c in checkpoints}

    results: Dict[str, object] = {}
    specs: Dict[str, Tuple[Callable, Callable, float]] = {
        "nls_gen": (
            lambda k: k ** 2 + GEN_NLS_PARAMS["c4"] * k ** 4,
            lambda u: -2.0 * u / (1.0 + GEN_NLS_PARAMS["sat"] * u),
            0.0,
        ),
        "nls_damped": (lambda k: k ** 2, lambda u: -2.0 * u, DAMPING_GAMMA),
    }

    for sys_name, (omega, phi, gamma) in specs.items():
        steps_fine = int(round(dt_model / 5e-4))
        steps_mid = int(round(dt_model / 1e-3))
        truth = ifrk4_nls(psi0, omega, phi, gamma, 5e-4, steps_fine, t_steps, L)
        ifrk_1e3 = ifrk4_nls(psi0, omega, phi, gamma, 1e-3, steps_mid, t_steps, L)
        dataset = strang_reference(psi0, omega, phi, gamma, solver_dt, save_every, t_steps, L)
        coarse = strang_reference(psi0, omega, phi, gamma, dt_model, 1, t_steps, L)
        sol_fine_grid = ifrk4_nls(resample_spectral(psi0, 2 * N), omega, phi, gamma, 1e-3, steps_mid, t_steps, L)
        ifrk_n2 = restrict_spectral(sol_fine_grid, N)

        diff = summary_stats(dataset, truth)
        own = summary_stats(ifrk_1e3, truth)
        bound = diff[f"t{t_steps}"][1] + own[f"t{t_steps}"][1]
        results[sys_name] = {
            "dataset_vs_ifrk4": diff,
            "ifrk4_step_error": own,
            "spatial_2N_vs_N": summary_stats(ifrk_n2, ifrk_1e3),
            "classical_coarse": summary_stats(coarse, truth),
            "bound": float(bound),
            "n_traj": n_traj,
            "t_steps": t_steps,
            "family_max_at_T": [float(trajectory_rel_l2(dataset, truth)[fam == f, -1].max()) for f in range(3) if (fam == f).any()],
        }

    # Positive control against exact moving soliton in a 2L periodic box
    box = 2.0 * L
    nb = 2 * N
    xb = np.arange(nb) * (box / nb) - box / 2.0
    amp, vel = 1.0, 1.5
    psi_ctrl = (amp / np.cosh(amp * xb) * np.exp(1j * vel * xb / 2.0))[None]
    sol_ctrl = ifrk4_nls(psi_ctrl, lambda k: k ** 2, lambda u: -2.0 * u, 0.0, 1e-3, int(round(dt_model / 1e-3)), t_steps, box)
    t_end = t_steps * dt_model
    exact_ctrl = (amp / np.cosh(amp * (xb - vel * t_end)) * np.exp(1j * (vel * xb / 2.0 + (amp ** 2 - vel ** 2 / 4.0) * t_end)))[None]
    ctrl_err = float(np.sqrt((np.abs(sol_ctrl[:, -1] - exact_ctrl) ** 2).sum() / (np.abs(exact_ctrl) ** 2).sum()))
    results["positive_control_exact_soliton"] = ctrl_err
    return results
