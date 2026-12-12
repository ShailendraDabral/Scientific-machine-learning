"""Time integrators and numerical quadrature for Hamiltonian PDEs."""

import math
from typing import Callable, Tuple
import numpy as np
import torch

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(16)


def integrate_zero(fn: Callable[[torch.Tensor], torch.Tensor], upper: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
    """Evaluate int_0^u fn(s) ds elementwise via 16-point Gauss-Legendre quadrature."""
    nodes = torch.tensor(_GL_NODES, dtype=upper.dtype, device=upper.device)
    weights = torch.tensor(_GL_WEIGHTS, dtype=upper.dtype, device=upper.device)
    flat = upper.reshape(-1)
    chunks = []
    for start in range(0, flat.numel(), chunk):
        v = flat[start : start + chunk]
        quad = 0.5 * v * (fn(0.5 * v.unsqueeze(-1) * (nodes + 1.0)) * weights).sum(-1)
        chunks.append(quad)
    return torch.cat(chunks).reshape(upper.shape)


def hamiltonian_grads(
    q: torch.Tensor,
    p: torch.Tensor,
    h_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    create_graph: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute dH/dQ, dH/dP, and H(Q, P) via autograd (works inside torch.no_grad)."""
    with torch.enable_grad():
        q_req = q if q.requires_grad else q.detach().requires_grad_(True)
        p_req = p if p.requires_grad else p.detach().requires_grad_(True)
        energy = h_fn(q_req, p_req)
        dq, dp = torch.autograd.grad(energy.sum(), (q_req, p_req), create_graph=create_graph)
    return dq, dp, energy


def stormer_verlet_step(
    q: torch.Tensor,
    p: torch.Tensor,
    h: float,
    canonical_weight: float,
    h_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    create_graph: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance (Q, P) by one explicit Stormer-Verlet step using canonical weight w = c / dx^d."""
    dq, _, h0 = hamiltonian_grads(q, p, h_fn, create_graph)
    p_half = p - 0.5 * h * canonical_weight * dq
    _, dp_half, _ = hamiltonian_grads(q, p_half, h_fn, create_graph)
    q_new = q + h * canonical_weight * dp_half
    dq_new, _, _ = hamiltonian_grads(q_new, p_half, h_fn, create_graph)
    p_new = p_half - 0.5 * h * canonical_weight * dq_new
    return q_new, p_new, h0


def naive_euler_step(
    q: torch.Tensor,
    p: torch.Tensor,
    h: float,
    canonical_weight: float,
    h_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    create_graph: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Explicit symplectic-gradient Euler step (non-symplectic baseline ablation)."""
    dq, dp, h0 = hamiltonian_grads(q, p, h_fn, create_graph)
    return q + h * canonical_weight * dp, p - h * canonical_weight * dq, h0


def nls_split_step(
    q: torch.Tensor,
    p: torch.Tensor,
    h: float,
    omega_k: torch.Tensor,
    phi_fn: Callable[[torch.Tensor], torch.Tensor],
    damp: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strang splitting step for NLS-type equations with exact local and Fourier linear flows."""
    psi = torch.complex(q, p)
    psi = psi * torch.exp(-0.5j * h * phi_fn(psi.abs() ** 2))
    lin_mult = torch.exp(-1j * h * omega_k - damp * h)
    psi = torch.fft.ifft(torch.fft.fft(psi, dim=-1) * lin_mult, dim=-1)
    psi = psi * torch.exp(-0.5j * h * phi_fn(psi.abs() ** 2))
    return psi.real, psi.imag


def sg_split_step(
    q: torch.Tensor,
    p: torch.Tensor,
    h: float,
    alpha_k: torch.Tensor,
    beta_k: torch.Tensor,
    force_fn: Callable[[torch.Tensor], torch.Tensor],
    nd: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strang splitting step for 1D or 2D sine-Gordon-type equations with exact sub-flows."""
    dims = tuple(range(-nd, 0))
    p = p - 0.5 * h * force_fn(q)
    uh, ph = torch.fft.fftn(q, dim=dims), torch.fft.fftn(p, dim=dims)
    omega = torch.sqrt(alpha_k * beta_k)
    cos_oh = torch.cos(omega * h)
    sinc_oh = h * torch.sinc(omega * h / math.pi)
    uh_new = cos_oh * uh + alpha_k * sinc_oh * ph
    ph_new = -beta_k * sinc_oh * uh + cos_oh * ph
    q = torch.fft.ifftn(uh_new, dim=dims).real
    p = torch.fft.ifftn(ph_new, dim=dims).real
    p = p - 0.5 * h * force_fn(q)
    return q, p
