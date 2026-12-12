"""Neural operator architectures, structure-preserving models, and classical reference solver."""

import math
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DAMPING_GAMMA, SYSTEM_REGISTRY, derivative_cutoff, model_dt, system_config
from .grids import meshgrid_ij, wavenumbers_1d, wavenumbers_2d
from .integrators import (
    integrate_zero,
    naive_euler_step,
    nls_split_step,
    sg_split_step,
    stormer_verlet_step,
)
from .systems import make_physics, true_functions


class ScalarMLP(nn.Module):
    """Two-hidden-layer tanh MLP for scalar functions, zero-initialized at the output layer."""

    def __init__(self, hidden: int, out_scale: float = 1.0, in_scale: float = 1.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.out_scale = float(out_scale)
        self.in_scale = float(in_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_scale * self.net((x / self.in_scale).unsqueeze(-1)).squeeze(-1)


class ScalarPoly(nn.Module):
    """Zero-initialized polynomial basis in x / in_scale for the library split-step baseline."""

    def __init__(self, powers: List[int], in_scale: float = 1.0, out_scale: float = 1.0) -> None:
        super().__init__()
        self.powers = list(powers)
        self.in_scale = float(in_scale)
        self.out_scale = float(out_scale)
        self.coeffs = nn.Parameter(torch.zeros(len(self.powers)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x / self.in_scale
        return self.out_scale * sum(self.coeffs[i] * (z ** p) for i, p in enumerate(self.powers))


class LSSOSplit(nn.Module):
    """Learned Split-Step Operator (LSSO; denoted SympFNO-S in experiment logs).

    Parameterizes a quadratic-plus-local Hamiltonian H_theta = H_lin + H_loc and advances
    the state via Strang splitting with exact linear and pointwise sub-flows.
      kind="mlp"  -> LSSO with smooth two-hidden-layer MLPs.
      kind="poly" -> Library split-step baseline with fixed polynomial bases.
    """

    K_SCALE: float = 10.0

    def __init__(
        self,
        system: str,
        dt: float,
        hidden: int,
        n_substeps: int = 1,
        kind: str = "mlp",
        L: float = 40.0,
    ) -> None:
        super().__init__()
        meta = SYSTEM_REGISTRY[system]
        self.system = system
        self.dt = float(dt)
        self.n_substeps = int(n_substeps)
        self.penalty_weight = 0.0
        self.kind = kind
        self.L = float(L)
        self.family = meta["family"]
        self.nd = meta["dim"]

        use_mlp = kind == "mlp"
        if self.family == "nls":
            self.omega_net = (
                ScalarMLP(hidden, out_scale=self.K_SCALE ** 2, in_scale=self.K_SCALE)
                if use_mlp
                else ScalarPoly([0, 2, 4, 6], self.K_SCALE, self.K_SCALE ** 2)
            )
            self.phi_net = ScalarMLP(hidden) if use_mlp else ScalarPoly([0, 1, 2, 3, 4])
        else:
            self.alpha_net = ScalarMLP(hidden, in_scale=self.K_SCALE) if use_mlp else ScalarPoly([0])
            self.beta_net = ScalarMLP(hidden, in_scale=self.K_SCALE) if use_mlp else ScalarPoly([0, 2, 4, 6], self.K_SCALE)
            self.force_net = (
                ScalarMLP(hidden, in_scale=math.pi) if use_mlp else ScalarPoly([0, 1, 2, 3, 4, 5], math.pi)
            )

    def alpha(self, k: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.alpha_net(k.abs()) + 0.5413)

    def beta(self, k: torch.Tensor) -> torch.Tensor:
        return (self.K_SCALE ** 2) * F.softplus(self.beta_net(k.abs()) - 4.0)

    def _k_grid(self, q: torch.Tensor) -> torch.Tensor:
        n = q.shape[-1]
        if self.nd == 2:
            return wavenumbers_2d(n, self.L, q.device, q.dtype)[2]
        return wavenumbers_1d(n, self.L, q.device, q.dtype)

    def step(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        k = self._k_grid(q)
        h = self.dt / self.n_substeps
        if self.family == "nls":
            omega_k = self.omega_net(k)
            for _ in range(self.n_substeps):
                q, p = nls_split_step(q, p, h, omega_k, self.phi_net)
        else:
            alpha_k, beta_k = self.alpha(k), self.beta(k)
            for _ in range(self.n_substeps):
                q, p = sg_split_step(q, p, h, alpha_k, beta_k, self.force_net, self.nd)
        return q, p

    def H_fn(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        n = q.shape[-1]
        cell = (self.L / n) ** self.nd
        n_tot = n ** self.nd
        k = self._k_grid(q)
        if self.family == "nls":
            psi = torch.complex(q, p)
            quad = (cell / n_tot * self.omega_net(k) * torch.fft.fft(psi, dim=-1).abs() ** 2).sum(-1)
            return quad + integrate_zero(self.phi_net, psi.abs() ** 2).sum(-1) * cell
        dims = tuple(range(-self.nd, 0))
        uh, ph = torch.fft.fftn(q, dim=dims), torch.fft.fftn(p, dim=dims)
        quad = (cell / (2.0 * n_tot) * (self.alpha(k) * ph.abs() ** 2 + self.beta(k) * uh.abs() ** 2)).flatten(
            -self.nd
        ).sum(-1)
        return quad + integrate_zero(self.force_net, q).flatten(-self.nd).sum(-1) * cell


def fourier_mode_indices(n_modes: int) -> List[int]:
    """Return balanced signed Fourier mode indices [0, 1, -1, 2, -2, ...]."""
    out, m = [0], 1
    while len(out) < n_modes:
        out.extend([m, -m])
        m += 1
    return out[:n_modes]


class LHVerlet(nn.Module):
    """Learned-Hamiltonian baseline advanced with explicit Stormer-Verlet (denoted SympFNO-V)."""

    def __init__(
        self,
        system: str,
        dt: float,
        k_modes: int,
        hidden: int,
        k_cut: float,
        n_substeps: int = 1,
        integrator: str = "verlet",
        deriv_filter: bool = True,
        L: float = 40.0,
    ) -> None:
        super().__init__()
        self.system = system
        self.dt = float(dt)
        self.k_cut = float(k_cut)
        self.n_substeps = int(n_substeps)
        self.integrator = integrator
        self.deriv_filter = bool(deriv_filter)
        self.penalty_weight = 0.0
        self.L = float(L)
        self.physics = make_physics(system, L)

        self.register_buffer("modes", torch.tensor(fourier_mode_indices(k_modes)))
        self.quad = nn.Parameter(torch.zeros(k_modes if system == "nls" else 2 * k_modes))
        self.g = nn.Sequential(
            nn.Linear(3, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def H_fn(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        n = q.shape[-1]
        dx = self.L / n
        k = wavenumbers_1d(n, self.L, q.device)
        kf = k * (k.abs() <= self.k_cut) if self.deriv_filter else k
        idx = self.modes % n
        if self.system == "nls":
            psi = torch.complex(q, p)
            ph = torch.fft.fft(psi, dim=-1)
            px = torch.fft.ifft(1j * kf * ph, dim=-1)
            feats = torch.stack([psi.abs() ** 2, px.abs() ** 2, q * px.imag - p * px.real], -1)
            quad = (self.quad * (ph.abs()[..., idx] * dx) ** 2).sum(-1)
        else:
            uh, ph = torch.fft.fft(q, dim=-1), torch.fft.fft(p, dim=-1)
            ux = torch.fft.ifft(1j * kf * uh, dim=-1).real
            feats = torch.stack([q, p, ux], -1)
            km = len(self.modes)
            quad = (self.quad[:km] * (uh.abs()[..., idx] * dx) ** 2).sum(-1) + (
                self.quad[km:] * (ph.abs()[..., idx] * dx) ** 2
            ).sum(-1)
        return self.g(feats).squeeze(-1).sum(-1) * dx + quad

    def step(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        canonical_weight = self.physics.weight / (self.L / q.shape[-1])
        h = self.dt / self.n_substeps
        step_fn = stormer_verlet_step if self.integrator == "verlet" else naive_euler_step
        for _ in range(self.n_substeps):
            q, p, _ = step_fn(q, p, h, canonical_weight, self.H_fn, create_graph=self.training)
        return q, p


class SpectralConv1d(nn.Module):
    """1D Fourier layer keeping the lowest `modes` frequencies."""

    def __init__(self, cin: int, cout: int, modes: int) -> None:
        super().__init__()
        self.modes = int(modes)
        self.weight = nn.Parameter(torch.randn(cin, cout, modes, dtype=torch.cfloat) / (cin * cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xh = torch.fft.rfft(x, dim=-1)
        out = torch.zeros(x.shape[0], self.weight.shape[1], xh.shape[-1], dtype=torch.cfloat, device=x.device)
        m = min(self.modes, xh.shape[-1])
        out[:, :, :m] = torch.einsum("bim,iom->bom", xh[:, :, :m], self.weight[:, :, :m])
        return torch.fft.irfft(out, n=x.shape[-1], dim=-1)


class SpectralConv2d(nn.Module):
    """2D Fourier layer keeping the lowest `(m1, m2)` positive and negative y/x modes."""

    def __init__(self, cin: int, cout: int, m1: int, m2: int) -> None:
        super().__init__()
        self.m1, self.m2 = int(m1), int(m2)
        self.w1 = nn.Parameter(torch.randn(cin, cout, m1, m2, dtype=torch.cfloat) / (cin * cout))
        self.w2 = nn.Parameter(torch.randn(cin, cout, m1, m2, dtype=torch.cfloat) / (cin * cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        xh = torch.fft.rfft2(x)
        out = torch.zeros(batch, self.w1.shape[1], height, width // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1, m2 = min(self.m1, height // 2), min(self.m2, width // 2 + 1)
        out[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", xh[:, :, :m1, :m2], self.w1[:, :, :m1, :m2])
        out[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", xh[:, :, -m1:, :m2], self.w2[:, :, :m1, :m2])
        return torch.fft.irfft2(out, s=(height, width))


class _BaseFNO(nn.Module):
    """Shared residual Fourier Neural Operator backbone parameterized by dimension."""

    def __init__(self, nd: int, modes: int, width: int, layers: int, penalty_weight: float = 0.0) -> None:
        super().__init__()
        self.nd = nd
        self.penalty_weight = float(penalty_weight)
        conv_cls = nn.Conv1d if nd == 1 else nn.Conv2d
        spec_cls = (lambda: SpectralConv1d(width, width, modes)) if nd == 1 else (lambda: SpectralConv2d(width, width, modes, modes))
        self.lift = conv_cls(2 + nd, width, 1)
        self.spec = nn.ModuleList([spec_cls() for _ in range(layers)])
        self.pw = nn.ModuleList([conv_cls(width, width, 1) for _ in range(layers)])
        self.proj = nn.Sequential(conv_cls(width, width, 1), nn.GELU(), conv_cls(width, 2, 1))

    def _coord_channels(self, q: torch.Tensor) -> torch.Tensor:
        batch, n = q.shape[0], q.shape[-1]
        grid_1d = torch.linspace(0.0, 1.0, n + 1, device=q.device)[:-1]
        if self.nd == 1:
            return grid_1d.view(1, 1, n).expand(batch, -1, -1)
        gx, gy = meshgrid_ij(grid_1d, grid_1d)
        return torch.stack([gx, gy])[None].expand(batch, -1, -1, -1)

    def step(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        coords = self._coord_channels(q)
        h = self.lift(torch.cat([torch.stack([q, p], 1), coords], 1))
        for i, (spec_layer, pw_layer) in enumerate(zip(self.spec, self.pw)):
            h = spec_layer(h) + pw_layer(h)
            if i < len(self.spec) - 1:
                h = F.gelu(h)
        delta = self.proj(h)
        return q + delta[:, 0], p + delta[:, 1]


class FNO1d(_BaseFNO):
    """1D Fourier Neural Operator residual time-stepper (PI-FNO when penalty_weight > 0)."""

    def __init__(self, modes: int, width: int, layers: int, penalty_weight: float = 0.0) -> None:
        super().__init__(1, modes, width, layers, penalty_weight)


class FNO2d(_BaseFNO):
    """2D Fourier Neural Operator residual time-stepper (PI-FNO when penalty_weight > 0)."""

    def __init__(self, modes: int, width: int, layers: int, penalty_weight: float = 0.0) -> None:
        super().__init__(2, modes, width, layers, penalty_weight)


class DeepONet(nn.Module):
    """Residual DeepONet baseline with periodic harmonic trunk features (fixed grid size N)."""

    def __init__(self, N: int, L: float, width: int, p_dim: int, harmonics: int) -> None:
        super().__init__()
        self.N = int(N)
        self.p_dim = int(p_dim)
        self.penalty_weight = 0.0
        x = torch.arange(N, dtype=torch.float32) * (L / N) - L / 2.0
        angles = 2.0 * math.pi * x[:, None] * torch.arange(1, harmonics + 1, dtype=torch.float32)[None, :] / L
        self.register_buffer("trunk_in", torch.cat([torch.sin(angles), torch.cos(angles)], -1))
        self.branch = nn.Sequential(
            nn.Linear(2 * N, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 2 * p_dim),
        )
        self.trunk = nn.Sequential(
            nn.Linear(2 * harmonics, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, p_dim),
        )
        self.bias = nn.Parameter(torch.zeros(2))

    def step(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if q.shape[-1] != self.N:
            raise ValueError(f"DeepONet expects grid size N={self.N}, got {q.shape[-1]}.")
        b = self.branch(torch.cat([q, p], -1)).view(-1, 2, self.p_dim)
        delta = torch.einsum("bcp,np->bcn", b, self.trunk(self.trunk_in)) / math.sqrt(self.p_dim) + self.bias.view(1, 2, 1)
        return q + delta[:, 0], p + delta[:, 1]


class SNOEnergy(nn.Module):
    """Energy functional E(u) = cell * sum_x Phi((K u)(x)) for symplectic shear maps."""

    def __init__(self, nd: int, width: int, modes: int, hidden: int, L: float = 40.0) -> None:
        super().__init__()
        self.nd = int(nd)
        self.modes = int(modes)
        self.L = float(L)
        self.lift = nn.Parameter(torch.randn(width) / math.sqrt(width))
        spec_shape = (width, modes) if nd == 1 else (2, width, modes, modes)
        self.spec = nn.Parameter(torch.randn(*spec_shape, dtype=torch.cfloat) / width)
        self.phi = nn.Sequential(
            nn.Linear(width, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.phi[-1].weight)
        nn.init.zeros_(self.phi[-1].bias)

    def apply_k(self, u: torch.Tensor) -> torch.Tensor:
        n = u.shape[-1]
        if self.nd == 1:
            uh = torch.fft.rfft(u, dim=-1)
            m = min(self.modes, uh.shape[-1])
            out = torch.zeros(u.shape[0], self.spec.shape[0], uh.shape[-1], dtype=uh.dtype, device=u.device)
            out[:, :, :m] = uh[:, None, :m] * self.spec[None, :, :m]
            ku = torch.fft.irfft(out, n=n, dim=-1)
        else:
            uh = torch.fft.rfft2(u)
            m = min(self.modes, n // 2)
            out = torch.zeros(u.shape[0], self.spec.shape[1], n, n // 2 + 1, dtype=uh.dtype, device=u.device)
            out[:, :, :m, :m] = uh[:, None, :m, :m] * self.spec[0][None, :, :m, :m]
            out[:, :, -m:, :m] = uh[:, None, -m:, :m] * self.spec[1][None, :, :m, :m]
            ku = torch.fft.irfft2(out, s=(n, n))
        lift_term = self.lift.view(1, -1, *([1] * self.nd)).to(u.dtype) * u.unsqueeze(1)
        return (ku + lift_term).movedim(1, -1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.phi(self.apply_k(u)).squeeze(-1).flatten(1).sum(-1) * (self.L / u.shape[-1]) ** self.nd


def sno_functional_grad(energy_mod: SNOEnergy, u: torch.Tensor, create_graph: bool) -> torch.Tensor:
    """Compute functional gradient dE/du / cell_volume via autograd."""
    with torch.enable_grad():
        u_req = u if u.requires_grad else u.detach().requires_grad_(True)
        grad, = torch.autograd.grad(energy_mod(u_req).sum(), u_req, create_graph=create_graph)
    return grad / (energy_mod.L / u.shape[-1]) ** energy_mod.nd


class SNO(nn.Module):
    """Symplectic Neural Operator (Makara et al., 2026) via alternating symplectic shears."""

    def __init__(self, system: str, blocks: int, width: int, modes: int, hidden: int, L: float = 40.0) -> None:
        super().__init__()
        nd = SYSTEM_REGISTRY[system]["dim"]
        self.penalty_weight = 0.0
        self.Ep = nn.ModuleList([SNOEnergy(nd, width, modes, hidden, L=L) for _ in range(blocks)])
        self.Eq = nn.ModuleList([SNOEnergy(nd, width, modes, hidden, L=L) for _ in range(blocks)])

    def step(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for ep, eq in zip(self.Ep, self.Eq):
            p = p + sno_functional_grad(ep, q, self.training)
            q = q + sno_functional_grad(eq, p, self.training)
        return q, p


class ClassicalSplit(nn.Module):
    """True-physics Strang split-step reference solver in PyTorch (0 learnable parameters)."""

    def __init__(self, system: str, dt: float, n_substeps: int = 1, L: float = 40.0) -> None:
        super().__init__()
        self.system = system
        self.dt = float(dt)
        self.n_substeps = int(n_substeps)
        self.penalty_weight = 0.0
        self.L = float(L)

    def step(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = q.shape[-1]
        h = self.dt / self.n_substeps
        tf = true_functions(self.system)
        meta = SYSTEM_REGISTRY[self.system]
        if meta["family"] == "nls":
            omega = tf["omega"](wavenumbers_1d(n, self.L, q.device, q.dtype))
            damp = DAMPING_GAMMA if self.system == "nls_damped" else 0.0
            for _ in range(self.n_substeps):
                q, p = nls_split_step(q, p, h, omega, tf["phi"], damp)
        else:
            nd = meta["dim"]
            k = wavenumbers_2d(n, self.L, q.device, q.dtype)[2] if nd == 2 else wavenumbers_1d(n, self.L, q.device, q.dtype).abs()
            ones = torch.ones_like(k)
            k2 = k ** 2
            for _ in range(self.n_substeps):
                q, p = sg_split_step(q, p, h, ones, k2, torch.sin, nd)
        return q, p


SympFNOSplit = LSSOSplit
SympFNOVerlet = LHVerlet


def count_parameters(model: nn.Module) -> int:
    """Count real scalar parameters (complex parameters count as two real entries)."""
    return sum(2 * p.numel() if p.is_complex() else p.numel() for p in model.parameters())


def match_fno_to_lsso(system: str, cfg: Dict[str, Any]) -> Dict[str, int]:
    """Find FNO width and modes matching LSSO's parameter count on the given system."""
    c = system_config(cfg, system)
    two_d = SYSTEM_REGISTRY[system]["dim"] == 2
    dt = model_dt(cfg)
    target = count_parameters(LSSOSplit(system, dt, c["sym_hidden"], c["n_substeps"], L=c["L"]))
    fno_cls = FNO2d if two_d else FNO1d
    best: Optional[Tuple[int, int, int]] = None
    for width in ([4, 6, 8] if two_d else [8]):
        for modes in range(1, c["N"] // (4 if two_d else 2) + 1):
            n_params = count_parameters(fno_cls(modes, width, c["fno_layers"]))
            if best is None or abs(n_params - target) < abs(best[2] - target):
                best = (modes, width, n_params)
    assert best is not None
    return {"modes": best[0], "width": best[1], "params": best[2], "target": target}


def build_model(
    system: str,
    name: str,
    cfg: Dict[str, Any],
    overrides: Optional[Dict[str, Any]] = None,
    pi_best_weights: Optional[Dict[str, float]] = None,
) -> nn.Module:
    """Instantiate a model or baseline by name for a target PDE system."""
    c = system_config(cfg, system)
    if overrides:
        c.update(overrides)
    two_d = SYSTEM_REGISTRY[system]["dim"] == 2
    dt = model_dt(cfg)
    k_cut = derivative_cutoff(cfg)

    if name == "lsso":
        return LSSOSplit(system, dt, c["sym_hidden"], c["n_substeps"], L=c["L"])
    if name == "library":
        return LSSOSplit(system, dt, c["sym_hidden"], c["n_substeps"], kind="poly", L=c["L"])
    if name in ("lh_verlet", "lh_verlet_euler", "lh_verlet_nofilter"):
        return LHVerlet(
            system,
            dt,
            c["k_modes"],
            c["sym_hidden"],
            k_cut,
            c["n_substeps"],
            integrator="euler" if name.endswith("euler") else "verlet",
            deriv_filter=not name.endswith("nofilter"),
            L=c["L"],
        )
    if name in ("fno", "pi_fno"):
        pen = c.get("pi_weight", (pi_best_weights or {}).get(system, 1.0)) if name == "pi_fno" else 0.0
        if two_d:
            return FNO2d(c["fno2d_modes"], c["fno2d_width"], c["fno_layers"], pen)
        return FNO1d(c["fno_modes"], c["fno_width"], c["fno_layers"], pen)
    if name == "fno_match_verlet":
        return FNO1d(c["small_modes"], c["small_width"], c["fno_layers"], 0.0)
    if name == "fno_match_lsso":
        mt = match_fno_to_lsso(system, cfg)
        fno_cls = FNO2d if two_d else FNO1d
        return fno_cls(mt["modes"], mt["width"], c["fno_layers"], 0.0)
    if name == "deeponet":
        return DeepONet(c["N"], c["L"], c["don_width"], c["don_p"], c["don_harmonics"])
    if name == "sno":
        sc = c.get("sno", cfg["sno"])
        return SNO(system, sc["blocks"], sc["width"], sc["modes"], sc["hidden"], L=c["L"])
    if name == "classical":
        return ClassicalSplit(system, dt, n_substeps=1, L=c["L"])
    raise ValueError(f"Unknown model name {name!r}.")
