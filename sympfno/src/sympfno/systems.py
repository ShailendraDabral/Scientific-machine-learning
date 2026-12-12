"""Test PDE systems: exact solutions, initial-condition generators, reference solvers, and invariants."""

from typing import Callable, Dict, Tuple
import numpy as np
import torch

from .config import DAMPING_GAMMA, GEN_NLS_PARAMS
from .grids import Grid1D, Grid2D, spectral_dx, wavenumbers_1d, wavenumbers_2d


# ---------------------------------------------------------------------------
# 1D Focusing NLS: i psi_t + psi_xx + 2|psi|^2 psi = 0
# ---------------------------------------------------------------------------

def nls_soliton(grid: Grid1D, t: float, amplitude: float, velocity: float, x0: float = 0.0, phase: float = 0.0) -> np.ndarray:
    """Exact moving bright soliton of the focusing cubic NLS."""
    env = amplitude / np.cosh(amplitude * (grid.x - x0 - velocity * t))
    return env * np.exp(1j * (velocity * grid.x / 2.0 + (amplitude ** 2 - velocity ** 2 / 4.0) * t + phase))


def nls_random_field(grid: Grid1D, rng: np.random.Generator, peak: float, n_modes: int = 6) -> np.ndarray:
    """Smooth complex periodic field constructed from low Fourier modes."""
    coeffs = np.zeros(grid.N, dtype=complex)
    for m in range(1, n_modes + 1):
        for s in (1, -1):
            coeffs[s * m] = rng.uniform(0.2, 1.0) / m * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi))
    psi = np.fft.ifft(coeffs)
    return psi * (peak / np.abs(psi).max())


def nls_initial_conditions(grid: Grid1D, n: int, rng: np.random.Generator, ood: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate equal thirds of single solitons, two-soliton superpositions, and random smooth fields."""
    out, fam = [], []
    n_each = n // 3
    for _ in range(n_each):
        amp = rng.uniform(*(1.5, 2.0) if ood else (0.6, 1.4))
        vel = rng.uniform(*(2.0, 3.0) if ood else (0.0, 2.0)) * rng.choice([-1, 1])
        out.append(nls_soliton(grid, 0.0, amp, vel, rng.uniform(-5.0, 5.0), rng.uniform(0.0, 2.0 * np.pi)))
        fam.append(0)
    for _ in range(n_each):
        amp_r, vel_r = ((1.2, 1.6), (2.5, 3.5)) if ood else ((0.6, 1.2), (1.0, 2.5))
        psi_pair = (
            nls_soliton(grid, 0.0, rng.uniform(*amp_r), rng.uniform(*vel_r), rng.uniform(-10.0, -4.0))
            + nls_soliton(grid, 0.0, rng.uniform(*amp_r), -rng.uniform(*vel_r), rng.uniform(4.0, 10.0), rng.uniform(0.0, 2.0 * np.pi))
        )
        out.append(psi_pair)
        fam.append(1)
    while len(out) < n:
        out.append(nls_random_field(grid, rng, rng.uniform(*(1.2, 1.6) if ood else (0.6, 1.2))))
        fam.append(2)
    psi = np.stack(out)
    return psi.real, psi.imag, np.array(fam)


def nls_general_simulate(
    q0: np.ndarray,
    p0: np.ndarray,
    grid: Grid1D,
    dt: float,
    save_every: int,
    n_saves: int,
    omega: Callable[[np.ndarray], np.ndarray],
    phi: Callable[[np.ndarray], np.ndarray],
    gamma: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strang split-step Fourier solver for i psi_t = omega(-i d_x) psi + phi(|psi|^2) psi - i gamma psi."""
    lin = np.exp(-1j * omega(grid.k) * dt - gamma * dt)
    psi = np.asarray(q0, dtype=np.float64) + 1j * np.asarray(p0, dtype=np.float64)
    out = np.empty((n_saves + 1,) + psi.shape, dtype=np.complex64)
    out[0] = psi
    for step_idx in range(1, n_saves + 1):
        for _ in range(save_every):
            psi = psi * np.exp(-0.5j * dt * phi(np.abs(psi) ** 2))
            psi = np.fft.ifft(np.fft.fft(psi, axis=-1) * lin, axis=-1)
            psi = psi * np.exp(-0.5j * dt * phi(np.abs(psi) ** 2))
        out[step_idx] = psi
    return out.real, out.imag


def nls_simulate(q0: np.ndarray, p0: np.ndarray, grid: Grid1D, dt: float, save_every: int, n_saves: int) -> Tuple[np.ndarray, np.ndarray]:
    """Reference Strang split-step solver for the focusing cubic NLS."""
    return nls_general_simulate(q0, p0, grid, dt, save_every, n_saves, lambda k: k ** 2, lambda u: -2.0 * u)


def nls_gen_omega(k: np.ndarray) -> np.ndarray:
    """Quartic-corrected dispersion relation omega(k) = k^2 + c4 k^4."""
    return k ** 2 + GEN_NLS_PARAMS["c4"] * k ** 4


def nls_gen_phi(u: np.ndarray) -> np.ndarray:
    """Saturable nonlinearity phi(u) = -2u / (1 + s u)."""
    return -2.0 * u / (1.0 + GEN_NLS_PARAMS["sat"] * u)


def nls_gen_potential(u: np.ndarray) -> np.ndarray:
    """Antiderivative G(u) of phi(u) with G(0) = 0."""
    sat = GEN_NLS_PARAMS["sat"]
    return -(2.0 / sat) * (u - np.log1p(sat * u) / sat)


def nls_gen_simulate(q0: np.ndarray, p0: np.ndarray, grid: Grid1D, dt: float, save_every: int, n_saves: int) -> Tuple[np.ndarray, np.ndarray]:
    """Reference solver for the generalised NLS with quartic dispersion and saturable nonlinearity."""
    return nls_general_simulate(q0, p0, grid, dt, save_every, n_saves, nls_gen_omega, nls_gen_phi)


def nls_damped_simulate(q0: np.ndarray, p0: np.ndarray, grid: Grid1D, dt: float, save_every: int, n_saves: int) -> Tuple[np.ndarray, np.ndarray]:
    """Reference solver for the damped cubic NLS (non-Hamiltonian)."""
    return nls_general_simulate(q0, p0, grid, dt, save_every, n_saves, lambda k: k ** 2, lambda u: -2.0 * u, gamma=DAMPING_GAMMA)


def nls_energy_np(q: np.ndarray, p: np.ndarray, grid: Grid1D) -> np.ndarray:
    psi = q + 1j * p
    px = np.fft.ifft(1j * grid.k * np.fft.fft(psi, axis=-1), axis=-1)
    return np.sum(np.abs(px) ** 2 - np.abs(psi) ** 4, -1) * grid.dx


def nls_scale_np(q: np.ndarray, p: np.ndarray, grid: Grid1D) -> np.ndarray:
    psi = q + 1j * p
    px = np.fft.ifft(1j * grid.k * np.fft.fft(psi, axis=-1), axis=-1)
    return np.sum(np.abs(px) ** 2 + np.abs(psi) ** 4, -1) * grid.dx


def nls_mass_np(q: np.ndarray, p: np.ndarray, grid: Grid1D) -> np.ndarray:
    return np.sum(q ** 2 + p ** 2, -1) * grid.dx


def nls_gen_energy_np(q: np.ndarray, p: np.ndarray, grid: Grid1D) -> np.ndarray:
    psi = q + 1j * p
    ph = np.fft.fft(psi, axis=-1)
    return np.sum(nls_gen_omega(grid.k) * np.abs(ph) ** 2, -1) * grid.dx / grid.N + np.sum(nls_gen_potential(np.abs(psi) ** 2), -1) * grid.dx


def nls_gen_scale_np(q: np.ndarray, p: np.ndarray, grid: Grid1D) -> np.ndarray:
    psi = q + 1j * p
    ph = np.fft.fft(psi, axis=-1)
    return (
        np.sum(np.abs(nls_gen_omega(grid.k)) * np.abs(ph) ** 2, -1) * grid.dx / grid.N
        + np.sum(np.abs(nls_gen_potential(np.abs(psi) ** 2)), -1) * grid.dx
    )


# ---------------------------------------------------------------------------
# 1D sine-Gordon: u_tt = u_xx - sin(u),  (Q, P) = (u, u_t)
# ---------------------------------------------------------------------------

def sg_breather(grid: Grid1D, t: float, omega: float, velocity: float = 0.0, x0: float = 0.0, t0: float = 0.0) -> np.ndarray:
    """Exact Lorentz-boosted sine-Gordon breather solution."""
    gamma = 1.0 / np.sqrt(1.0 - velocity ** 2)
    s = np.sqrt(1.0 - omega ** 2)
    x_rel = gamma * (grid.x - x0 - velocity * t)
    t_rel = gamma * (t - velocity * (grid.x - x0)) + t0
    return 4.0 * np.arctan(s / omega * np.sin(omega * t_rel) / np.cosh(s * x_rel))


def sg_kink_antikink(grid: Grid1D, t: float, velocity: float, x0: float = 0.0) -> np.ndarray:
    """Exact sine-Gordon kink-antikink collision solution."""
    gamma = 1.0 / np.sqrt(1.0 - velocity ** 2)
    return 4.0 * np.arctan(np.sinh(gamma * velocity * t) / (velocity * np.cosh(gamma * (grid.x - x0))))


def with_velocity(fn: Callable[[float], np.ndarray], t: float, delta: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
    """Compute field value and centred finite-difference time derivative at time t."""
    return fn(t), (fn(t + delta) - fn(t - delta)) / (2.0 * delta)


def sg_random_field(grid: Grid1D, rng: np.random.Generator, peak: float, n_modes: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    u = np.zeros(grid.N)
    p = np.zeros(grid.N)
    for m in range(1, n_modes + 1):
        kx = 2.0 * np.pi * m * (grid.x + grid.L / 2.0) / grid.L
        u += rng.uniform(0.2, 1.0) / m * np.cos(kx + rng.uniform(0.0, 2.0 * np.pi))
        p += rng.uniform(0.2, 1.0) / m * np.cos(kx + rng.uniform(0.0, 2.0 * np.pi))
    return u * peak / np.abs(u).max(), p * 0.5 * peak / np.abs(p).max()


def sg_initial_conditions(grid: Grid1D, n: int, rng: np.random.Generator, ood: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    qs, ps, fam = [], [], []
    n_each = n // 3
    for _ in range(n_each):
        omega = rng.uniform(*(0.15, 0.35) if ood else (0.4, 0.9))
        vel = rng.uniform(*(0.5, 0.7) if ood else (0.0, 0.5)) * rng.choice([-1, 1])
        x0, t0 = rng.uniform(-8.0, 8.0), rng.uniform(0.0, 2.0 * np.pi)
        u, p = with_velocity(lambda t, w=omega, v=vel, x=x0, tt=t0: sg_breather(grid, t, w, v, x, tt), 0.0)
        qs.append(u)
        ps.append(p)
        fam.append(0)
    for _ in range(n_each):
        vel = rng.uniform(*(0.85, 0.95) if ood else (0.3, 0.8))
        tc, x0 = rng.uniform(0.8, 2.5), rng.uniform(-8.0, 8.0)
        u, p = with_velocity(lambda t, v=vel, c=tc, x=x0: sg_kink_antikink(grid, t - c, v, x), 0.0)
        qs.append(u)
        ps.append(p)
        fam.append(1)
    while len(qs) < n:
        u, p = sg_random_field(grid, rng, rng.uniform(*(1.0, 2.0) if ood else (0.3, 1.0)))
        qs.append(u)
        ps.append(p)
        fam.append(2)
    return np.stack(qs), np.stack(ps), np.array(fam)


def _sg_strang_simulate(
    q0: np.ndarray,
    p0: np.ndarray,
    k_r: np.ndarray,
    dt: float,
    save_every: int,
    n_saves: int,
    rfft_fn: Callable[[np.ndarray], np.ndarray],
    irfft_fn: Callable[[np.ndarray], np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Shared Strang split-step Fourier integrator for 1D and 2D sine-Gordon."""
    cos_k = np.cos(k_r * dt)
    sinc_k = dt * np.sinc(k_r * dt / np.pi)
    ksin_k = -k_r * np.sin(k_r * dt)
    u = np.asarray(q0, dtype=np.float64)
    p = np.asarray(p0, dtype=np.float64)
    u_out = np.empty((n_saves + 1,) + u.shape, dtype=np.float32)
    v_out = np.empty_like(u_out)
    u_out[0], v_out[0] = u, p
    for step_idx in range(1, n_saves + 1):
        for _ in range(save_every):
            p = p - 0.5 * dt * np.sin(u)
            uh, ph = rfft_fn(u), rfft_fn(p)
            uh, ph = cos_k * uh + sinc_k * ph, ksin_k * uh + cos_k * ph
            u, p = irfft_fn(uh), irfft_fn(ph)
            p = p - 0.5 * dt * np.sin(u)
        u_out[step_idx], v_out[step_idx] = u, p
    return u_out, v_out


def sg_simulate(q0: np.ndarray, p0: np.ndarray, grid: Grid1D, dt: float, save_every: int, n_saves: int) -> Tuple[np.ndarray, np.ndarray]:
    """Strang split-step Fourier solver for 1D sine-Gordon."""
    return _sg_strang_simulate(
        q0,
        p0,
        grid.kr,
        dt,
        save_every,
        n_saves,
        lambda a: np.fft.rfft(a, axis=-1),
        lambda a: np.fft.irfft(a, n=grid.N, axis=-1),
    )


def _sg_ux_np(q: np.ndarray, grid: Grid1D) -> np.ndarray:
    return np.fft.irfft(1j * grid.kr * np.fft.rfft(q, axis=-1), n=grid.N, axis=-1)


def sg_energy_np(q: np.ndarray, p: np.ndarray, grid: Grid1D) -> np.ndarray:
    return np.sum(0.5 * p ** 2 + 0.5 * _sg_ux_np(q, grid) ** 2 + 1.0 - np.cos(q), -1) * grid.dx


def sg_momentum_np(q: np.ndarray, p: np.ndarray, grid: Grid1D) -> np.ndarray:
    return -np.sum(p * _sg_ux_np(q, grid), -1) * grid.dx


def sg_momentum_scale_np(q: np.ndarray, p: np.ndarray, grid: Grid1D) -> np.ndarray:
    return np.sqrt(np.sum(p ** 2, -1) * grid.dx * np.sum(_sg_ux_np(q, grid) ** 2, -1) * grid.dx) + 1e-12


# ---------------------------------------------------------------------------
# 2D sine-Gordon: u_tt = u_xx + u_yy - sin(u)
# ---------------------------------------------------------------------------

def sg2d_lump(
    grid: Grid2D, t: float, omega: float, velocity: float, angle: float, cx: float, cy: float, t0: float
) -> np.ndarray:
    """Lorentz-boosted radial breather profile (initial condition)."""
    gamma = 1.0 / np.sqrt(1.0 - velocity ** 2)
    s = np.sqrt(1.0 - omega ** 2)
    xp = (grid.X - cx) * np.cos(angle) + (grid.Y - cy) * np.sin(angle)
    xq = -(grid.X - cx) * np.sin(angle) + (grid.Y - cy) * np.cos(angle)
    x_rel = gamma * (xp - velocity * t)
    t_rel = gamma * (t - velocity * xp) + t0
    return 4.0 * np.arctan(s / omega * np.sin(omega * t_rel) / np.cosh(s * np.sqrt(x_rel ** 2 + xq ** 2)))


def sg2d_random_field(grid: Grid2D, rng: np.random.Generator, peak: float, modes: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    u = np.zeros_like(grid.X)
    p = np.zeros_like(grid.X)
    for a in range(-modes, modes + 1):
        for b in range(0, modes + 1):
            if (a, b) == (0, 0) or (b == 0 and a < 0):
                continue
            phase = 2.0 * np.pi * (a * (grid.X + grid.L / 2.0) + b * (grid.Y + grid.L / 2.0)) / grid.L
            u += rng.uniform(0.2, 1.0) / (abs(a) + abs(b)) * np.cos(phase + rng.uniform(0.0, 2.0 * np.pi))
            p += rng.uniform(0.2, 1.0) / (abs(a) + abs(b)) * np.cos(phase + rng.uniform(0.0, 2.0 * np.pi))
    return u * peak / np.abs(u).max(), p * 0.5 * peak / np.abs(p).max()


def sg2d_initial_conditions(grid: Grid2D, n: int, rng: np.random.Generator, ood: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    del ood
    qs, ps, fam = [], [], []
    n_each = n // 3
    for _ in range(n_each):
        w, v, ang = rng.uniform(0.4, 0.8), rng.uniform(0.0, 0.4), rng.uniform(0.0, 2.0 * np.pi)
        cx, cy, t0 = rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0), rng.uniform(0.0, 2.0 * np.pi)
        u, p = with_velocity(lambda t, w=w, v=v, ang=ang, cx=cx, cy=cy, t0=t0: sg2d_lump(grid, t, w, v, ang, cx, cy, t0), 0.0)
        qs.append(u)
        ps.append(p)
        fam.append(0)
    for _ in range(n_each):
        w, v, ang, dist = rng.uniform(0.4, 0.8), rng.uniform(0.2, 0.5), rng.uniform(0.0, 2.0 * np.pi), rng.uniform(5.0, 8.0)
        ca, sa = np.cos(ang), np.sin(ang)
        u, p = with_velocity(
            lambda t, w=w, v=v, ang=ang, d=dist, ca=ca, sa=sa: (
                sg2d_lump(grid, t, w, v, ang, -d * ca, -d * sa, 0.0)
                + sg2d_lump(grid, t, w, v, ang + np.pi, d * ca, d * sa, 1.0)
            ),
            0.0,
        )
        qs.append(u)
        ps.append(p)
        fam.append(1)
    while len(qs) < n:
        u, p = sg2d_random_field(grid, rng, rng.uniform(0.3, 1.0))
        qs.append(u)
        ps.append(p)
        fam.append(2)
    return np.stack(qs), np.stack(ps), np.array(fam)


def sg2d_simulate(q0: np.ndarray, p0: np.ndarray, grid: Grid2D, dt: float, save_every: int, n_saves: int) -> Tuple[np.ndarray, np.ndarray]:
    """Strang split-step Fourier solver for 2D sine-Gordon."""
    return _sg_strang_simulate(
        q0,
        p0,
        grid.kabs_r,
        dt,
        save_every,
        n_saves,
        np.fft.rfft2,
        lambda a: np.fft.irfft2(a, s=(grid.N, grid.N)),
    )


def _sg2d_grad_np(q: np.ndarray, grid: Grid2D) -> Tuple[np.ndarray, np.ndarray]:
    uh = np.fft.rfft2(q)
    return (
        np.fft.irfft2(1j * grid.KX * uh, s=(grid.N, grid.N)),
        np.fft.irfft2(1j * grid.KY * uh, s=(grid.N, grid.N)),
    )


def sg2d_energy_np(q: np.ndarray, p: np.ndarray, grid: Grid2D) -> np.ndarray:
    ux, uy = _sg2d_grad_np(q, grid)
    return np.sum(0.5 * p ** 2 + 0.5 * (ux ** 2 + uy ** 2) + 1.0 - np.cos(q), axis=(-2, -1)) * grid.dx ** 2


def sg2d_momentum_np(q: np.ndarray, p: np.ndarray, grid: Grid2D) -> np.ndarray:
    return -np.sum(p * _sg2d_grad_np(q, grid)[0], axis=(-2, -1)) * grid.dx ** 2


def sg2d_momentum_scale_np(q: np.ndarray, p: np.ndarray, grid: Grid2D) -> np.ndarray:
    ux = _sg2d_grad_np(q, grid)[0]
    return np.sqrt(np.sum(p ** 2, axis=(-2, -1)) * np.sum(ux ** 2, axis=(-2, -1))) * grid.dx ** 2 + 1e-12


SYSDEF: Dict[str, Dict] = {
    "nls": {
        "ics": nls_initial_conditions,
        "simulate": nls_simulate,
        "energy": nls_energy_np,
        "scale": nls_scale_np,
        "inv2": nls_mass_np,
        "inv2_scale": nls_mass_np,
        "inv2_name": "mass",
        "families": ["single soliton", "two-soliton collision", "random smooth"],
        "dim": 1,
        "conservative": True,
    },
    "sine_gordon": {
        "ics": sg_initial_conditions,
        "simulate": sg_simulate,
        "energy": sg_energy_np,
        "scale": sg_energy_np,
        "inv2": sg_momentum_np,
        "inv2_scale": sg_momentum_scale_np,
        "inv2_name": "momentum",
        "families": ["moving breather", "kink-antikink collision", "random smooth"],
        "dim": 1,
        "conservative": True,
    },
    "nls_gen": {
        "ics": nls_initial_conditions,
        "simulate": nls_gen_simulate,
        "energy": nls_gen_energy_np,
        "scale": nls_gen_scale_np,
        "inv2": nls_mass_np,
        "inv2_scale": nls_mass_np,
        "inv2_name": "mass",
        "families": ["single soliton", "two-soliton collision", "random smooth"],
        "dim": 1,
        "conservative": True,
    },
    "nls_damped": {
        "ics": nls_initial_conditions,
        "simulate": nls_damped_simulate,
        "energy": nls_energy_np,
        "scale": nls_scale_np,
        "inv2": nls_mass_np,
        "inv2_scale": nls_mass_np,
        "inv2_name": "mass",
        "families": ["single soliton", "two-soliton collision", "random smooth"],
        "dim": 1,
        "conservative": False,
    },
    "sg2d": {
        "ics": sg2d_initial_conditions,
        "simulate": sg2d_simulate,
        "energy": sg2d_energy_np,
        "scale": sg2d_energy_np,
        "inv2": sg2d_momentum_np,
        "inv2_scale": sg2d_momentum_scale_np,
        "inv2_name": "momentum",
        "families": ["moving lump", "lump collision", "random smooth"],
        "dim": 2,
        "conservative": True,
    },
}


# ---------------------------------------------------------------------------
# PyTorch invariant evaluators (differentiable for PI-FNO and LH-Verlet)
# ---------------------------------------------------------------------------

class NLSPhysics:
    """Canonical structure and discrete invariants for 1D NLS-type systems."""

    weight: float = 0.5

    def __init__(self, L: float = 40.0) -> None:
        self.L = float(L)

    def _fields(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
        n = q.shape[-1]
        psi = torch.complex(q, p)
        px = spectral_dx(psi, wavenumbers_1d(n, self.L, q.device, q.dtype))
        return psi, px, self.L / n

    def energy(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        psi, px, dx = self._fields(q, p)
        return torch.sum(px.abs() ** 2 - psi.abs() ** 4, -1) * dx

    def scale(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        psi, px, dx = self._fields(q, p)
        return torch.sum(px.abs() ** 2 + psi.abs() ** 4, -1) * dx

    def inv2(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return torch.sum(q ** 2 + p ** 2, -1) * self.L / q.shape[-1]

    def inv2_scale(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return self.inv2(q, p)

    def lin_norm(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return torch.sum(q ** 2 + p ** 2, -1)


class NLSGenPhysics(NLSPhysics):
    """Discrete Hamiltonian and positive energy scale for generalised NLS."""

    def _parts(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
        n = q.shape[-1]
        k = wavenumbers_1d(n, self.L, q.device, q.dtype)
        psi = torch.complex(q, p)
        sat = GEN_NLS_PARAMS["sat"]
        u = psi.abs() ** 2
        quad = (k ** 2 + GEN_NLS_PARAMS["c4"] * k ** 4) * torch.fft.fft(psi, dim=-1).abs() ** 2 / n
        loc = -(2.0 / sat) * (u - torch.log1p(sat * u) / sat)
        return quad, loc, self.L / n

    def energy(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        quad, loc, dx = self._parts(q, p)
        return (quad.sum(-1) + loc.sum(-1)) * dx

    def scale(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        quad, loc, dx = self._parts(q, p)
        return (quad.abs().sum(-1) + loc.abs().sum(-1)) * dx


class SGPhysics:
    """Canonical structure and discrete invariants for 1D sine-Gordon."""

    weight: float = 1.0

    def __init__(self, L: float = 40.0) -> None:
        self.L = float(L)

    def _ux(self, q: torch.Tensor) -> torch.Tensor:
        return spectral_dx(q, wavenumbers_1d(q.shape[-1], self.L, q.device, q.dtype)).real

    def energy(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return torch.sum(0.5 * p ** 2 + 0.5 * self._ux(q) ** 2 + 1.0 - torch.cos(q), -1) * self.L / q.shape[-1]

    def scale(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return self.energy(q, p) + 1e-12

    def inv2(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return -torch.sum(p * self._ux(q), -1) * self.L / q.shape[-1]

    def inv2_scale(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        dx = self.L / q.shape[-1]
        return torch.sqrt(torch.sum(p ** 2, -1) * dx * torch.sum(self._ux(q) ** 2, -1) * dx) + 1e-12

    def lin_norm(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        k = wavenumbers_1d(q.shape[-1], self.L, q.device, q.dtype)
        return torch.sum(torch.fft.fft(p, dim=-1).abs() ** 2 + (1.0 + k ** 2) * torch.fft.fft(q, dim=-1).abs() ** 2, -1)


class SG2DPhysics:
    """Canonical structure and discrete invariants for 2D sine-Gordon."""

    weight: float = 1.0

    def __init__(self, L: float = 40.0) -> None:
        self.L = float(L)

    def _grad(self, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        kx, ky, _ = wavenumbers_2d(q.shape[-1], self.L, q.device, q.dtype)
        uh = torch.fft.fft2(q)
        return torch.fft.ifft2(1j * kx * uh).real, torch.fft.ifft2(1j * ky * uh).real

    def energy(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        ux, uy = self._grad(q)
        cell_area = (self.L / q.shape[-1]) ** 2
        return torch.sum((0.5 * p ** 2 + 0.5 * (ux ** 2 + uy ** 2) + 1.0 - torch.cos(q)).flatten(-2), -1) * cell_area

    def scale(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return self.energy(q, p) + 1e-12

    def inv2(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        cell_area = (self.L / q.shape[-1]) ** 2
        return -torch.sum((p * self._grad(q)[0]).flatten(-2), -1) * cell_area

    def inv2_scale(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        cell_area = (self.L / q.shape[-1]) ** 2
        ux = self._grad(q)[0]
        return torch.sqrt(torch.sum((p ** 2).flatten(-2), -1) * cell_area * torch.sum((ux ** 2).flatten(-2), -1) * cell_area) + 1e-12


def make_physics(system: str, L: float = 40.0):
    """Instantiate the PyTorch physics evaluator for a named system."""
    if system in ("nls", "nls_damped"):
        return NLSPhysics(L)
    if system == "nls_gen":
        return NLSGenPhysics(L)
    if system == "sine_gordon":
        return SGPhysics(L)
    if system == "sg2d":
        return SG2DPhysics(L)
    raise ValueError(f"Unknown system {system!r}")


def true_functions(system: str) -> Dict[str, Callable]:
    """Return the exact analytical dispersion/nonlinearity callables for a system."""
    if system == "nls_gen":
        return {
            "omega": lambda k: k ** 2 + GEN_NLS_PARAMS["c4"] * k ** 4,
            "phi": lambda u: -2.0 * u / (1.0 + GEN_NLS_PARAMS["sat"] * u),
        }
    if system in ("nls", "nls_damped"):
        return {"omega": lambda k: k ** 2, "phi": lambda u: -2.0 * u}
    return {"alpha": lambda k: torch.ones_like(k), "beta": lambda k: k ** 2, "force": torch.sin}
