"""Generate architectural flowchart and live PDE simulation/conservation visuals in assets/."""

import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch

from sympfno.config import build_run_config, model_dt
from sympfno.evaluation import check_mass_conservation_precision
from sympfno.grids import Grid1D
from sympfno.models import LSSOSplit
from sympfno.systems import (
    nls_energy_np,
    nls_mass_np,
    nls_simulate,
    nls_soliton,
    sg_energy_np,
    sg_kink_antikink,
    sg_momentum_np,
    sg_simulate,
    with_velocity,
)


def _draw_box(ax, x, y, w, h, title, body, fc="#f7f9fc", ec="#2b4c7e", lw=1.6):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(x + w / 2.0, y + h * 0.66, title, ha="center", va="center", fontsize=10, fontweight="bold", color="#14233c")
    ax.text(x + w / 2.0, y + h * 0.30, body, ha="center", va="center", fontsize=8.4, color="#2d3a4b")


def _arrow(ax, x0, y0, x1, y1, color="#334155"):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, shrinkA=2, shrinkB=2),
    )


def generate_flowchart(out_path: str) -> None:
    """Render the LSSO Strang-splitting architecture and structural guarantee diagram."""
    fig, ax = plt.subplots(figsize=(12.5, 6.4), dpi=200)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.955,
        "Learned Split-Step Operator (LSSO): Exact-Subflow Strang Splitting",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.5,
        0.915,
        r"Ansatz $H_\theta = H_{\mathrm{lin}} + H_{\mathrm{loc}}$  |  One step $\Phi_{\theta,h} = \Phi^{\mathrm{loc}}_{h/2} \circ \Phi^{\mathrm{lin}}_{h} \circ \Phi^{\mathrm{loc}}_{h/2}$",
        ha="center",
        va="center",
        fontsize=10,
        color="#334155",
    )

    # Top row: NLS branch
    ax.text(0.03, 0.80, "NLS Family", fontsize=10.5, fontweight="bold", color="#1d4ed8")
    _draw_box(ax, 0.03, 0.61, 0.14, 0.14, "Input State", r"$\psi = Q + i P$" "\n" r"on periodic grid", fc="#eef4ff", ec="#1d4ed8")
    _draw_box(ax, 0.21, 0.61, 0.17, 0.14, "Half Local Flow", r"$\psi \leftarrow e^{-i\frac{h}{2}\varphi_\theta(|\psi|^2)}\psi$" "\n" r"(exact; $|\psi_n|$ invariant)", fc="#f0fdf4", ec="#15803d")
    _draw_box(ax, 0.42, 0.61, 0.19, 0.14, "Exact Linear Flow", r"$\hat\psi_k \leftarrow e^{-ih\omega_\theta(k)}\hat\psi_k$" "\n" r"via FFT / IFFT", fc="#fffbeb", ec="#b45309")
    _draw_box(ax, 0.65, 0.61, 0.17, 0.14, "Half Local Flow", r"$\psi \leftarrow e^{-i\frac{h}{2}\varphi_\theta(|\psi|^2)}\psi$" "\n" r"(symmetric finish)", fc="#f0fdf4", ec="#15803d")
    _draw_box(ax, 0.86, 0.61, 0.11, 0.14, "Next State", r"$(Q', P')$" "\n" r"at $t + h$", fc="#eef4ff", ec="#1d4ed8")

    _arrow(ax, 0.17, 0.68, 0.21, 0.68)
    _arrow(ax, 0.38, 0.68, 0.42, 0.68)
    _arrow(ax, 0.61, 0.68, 0.65, 0.68)
    _arrow(ax, 0.82, 0.68, 0.86, 0.68)

    # Middle row: Sine-Gordon branch (1D and 2D)
    ax.text(0.03, 0.51, "Sine-Gordon Family (1D & 2D)", fontsize=10.5, fontweight="bold", color="#7c2d12")
    _draw_box(ax, 0.03, 0.32, 0.14, 0.14, "Input State", r"$(u, p) = (Q, P)$" "\n" r"$N$ or $N \times N$ grid", fc="#fef2f2", ec="#991b1b")
    _draw_box(ax, 0.21, 0.32, 0.17, 0.14, "Half Kick Flow", r"$p \leftarrow p - \frac{h}{2}F_\theta(u)$" "\n" r"(exact local kick)", fc="#f0fdf4", ec="#15803d")
    _draw_box(ax, 0.42, 0.32, 0.19, 0.14, "Exact Mode Rotation", r"$\Omega = \sqrt{\alpha_\theta(|k|)\beta_\theta(|k|)}$" "\n" r"$\alpha_\theta, \beta_\theta > 0$ (softplus)", fc="#fffbeb", ec="#b45309")
    _draw_box(ax, 0.65, 0.32, 0.17, 0.14, "Half Kick Flow", r"$p \leftarrow p - \frac{h}{2}F_\theta(u)$" "\n" r"(time-reversible)", fc="#f0fdf4", ec="#15803d")
    _draw_box(ax, 0.86, 0.32, 0.11, 0.14, "Next State", r"$(u', p')$" "\n" r"at $t + h$", fc="#fef2f2", ec="#991b1b")

    _arrow(ax, 0.17, 0.39, 0.21, 0.39)
    _arrow(ax, 0.38, 0.39, 0.42, 0.39)
    _arrow(ax, 0.61, 0.39, 0.65, 0.39)
    _arrow(ax, 0.82, 0.39, 0.86, 0.39)

    # Bottom row: Structural Guarantees (Proposition 1)
    _draw_box(
        ax,
        0.03,
        0.06,
        0.21,
        0.16,
        "1. Symplectic & Reversible",
        "Composition of exact Hamiltonian\n" r"flows; $\Phi_{\theta,h}^{-1} = \Phi_{\theta,-h}$" " for all " r"$\theta$",
        fc="#f8fafc",
        ec="#0f766e",
    )
    _draw_box(
        ax,
        0.27,
        0.06,
        0.21,
        0.16,
        "2. Unconditional Linear Stability",
        "Unitary multiplier (NLS) or\n" "exact mode rotation (SG):\nno step-size stability limit",
        fc="#f8fafc",
        ec="#0f766e",
    )
    _draw_box(
        ax,
        0.51,
        0.06,
        0.22,
        0.16,
        "3. Exact NLS Mass Conservation",
        "Parseval + unit-modulus kick:\n" r"$\sum |\psi_n|^2$ invariant to $10^{-14}$" "\nin float64 (even random weights)",
        fc="#f8fafc",
        ec="#0f766e",
    )
    _draw_box(
        ax,
        0.76,
        0.06,
        0.21,
        0.16,
        "4. Gauge-Free Discovery",
        "Resolution-independent MLPs\n" r"recover $\omega(k) - \omega(0)$ & $\varphi(u)$" "\n(8.7k-13.1k params)",
        fc="#f8fafc",
        ec="#0f766e",
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_simulation_figure(out_path: str) -> None:
    """Run live 1D NLS collision, 1D SG kink-antikink collision, and float64 mass conservation check."""
    grid = Grid1D(40.0, 256)
    dt_solver = 1e-3
    save_every = 10
    n_saves = 500

    # 1. NLS two-soliton collision
    psi0 = nls_soliton(grid, 0.0, 1.1, 1.8, x0=-7.0) + nls_soliton(grid, 0.0, 0.9, -1.8, x0=7.0, phase=0.5)
    q_nls, p_nls = nls_simulate(psi0.real, psi0.imag, grid, dt_solver, save_every, n_saves)
    amp_nls = np.sqrt(q_nls ** 2 + p_nls ** 2)
    e_nls = nls_energy_np(q_nls, p_nls, grid)
    m_nls = nls_mass_np(q_nls, p_nls, grid)
    e_drift_nls = np.abs(e_nls - e_nls[0]) / np.maximum(np.abs(e_nls[0]), 1e-8)
    m_drift_nls = np.abs(m_nls - m_nls[0]) / m_nls[0]

    # 2. Sine-Gordon kink-antikink collision
    u0_sg, p0_sg = with_velocity(lambda t: sg_kink_antikink(grid, t - 2.0, 0.6, x0=0.0), 0.0)
    u_sg, v_sg = sg_simulate(u0_sg, p0_sg, grid, dt_solver, save_every, n_saves)
    e_sg = sg_energy_np(u_sg, v_sg, grid)
    mom_sg = sg_momentum_np(u_sg, v_sg, grid)
    e_drift_sg = np.abs(e_sg - e_sg[0]) / e_sg[0]
    mom_drift_sg = np.abs(mom_sg - mom_sg[0]) / (np.max(np.abs(mom_sg)) + 1e-8)

    # 3. Untrained random-weight LSSO float64 vs float32 discrete mass conservation
    cfg = build_run_config("paper")
    model = LSSOSplit("nls", model_dt(cfg), cfg["sym_hidden"], kind="mlp", L=cfg["L"])
    gen = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen) * 0.3)

    q_t = torch.from_numpy(psi0.real[None])
    p_t = torch.from_numpy(psi0.imag[None])
    mass_curves = {}
    for dtype, label in ((torch.float32, "LSSO random weights (float32)"), (torch.float64, "LSSO random weights (float64)")):
        import copy
        m_cp = copy.deepcopy(model).to(dtype).eval()
        q, p = q_t.to(dtype), p_t.to(dtype)
        m0 = float((q ** 2 + p ** 2).sum())
        drifts = []
        with torch.no_grad():
            for _ in range(n_saves):
                q, p = m_cp.step(q, p)
                drifts.append(abs(float((q ** 2 + p ** 2).sum()) / m0 - 1.0))
        mass_curves[label] = np.array(drifts)

    t_axis = np.arange(n_saves + 1) * 0.01
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=180)

    im0 = axes[0].imshow(
        amp_nls.T,
        aspect="auto",
        origin="lower",
        extent=[0.0, 5.0, -20.0, 20.0],
        cmap="viridis",
    )
    axes[0].set_title("1D NLS Two-Soliton Collision ($|\\psi|$)")
    axes[0].set_xlabel("Time $t$")
    axes[0].set_ylabel("Space $x$")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(
        u_sg.T,
        aspect="auto",
        origin="lower",
        extent=[0.0, 5.0, -20.0, 20.0],
        cmap="RdBu_r",
    )
    axes[1].set_title("1D Sine-Gordon Kink-Antikink ($u$)")
    axes[1].set_xlabel("Time $t$")
    axes[1].set_ylabel("Space $x$")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].semilogy(t_axis[1:], np.maximum(mass_curves["LSSO random weights (float64)"], 1e-16), lw=1.8, label="LSSO random weights mass drift (float64)")
    axes[2].semilogy(t_axis[1:], np.maximum(mass_curves["LSSO random weights (float32)"], 1e-16), lw=1.8, label="LSSO random weights mass drift (float32)")
    axes[2].semilogy(t_axis[1:], np.maximum(e_drift_nls[1:], 1e-16), "--", lw=1.3, label="Ref. NLS Strang energy drift (float32)")
    axes[2].semilogy(t_axis[1:], np.maximum(e_drift_sg[1:], 1e-16), ":", lw=1.5, label="Ref. SG Strang energy drift (float32)")
    axes[2].set_title("Structural Invariance (Proposition 1)")
    axes[2].set_xlabel("Time $t$")
    axes[2].set_ylabel("Normalized relative drift")
    axes[2].set_ylim(1e-16, 1e-1)
    axes[2].legend(fontsize=7.3, loc="center left", bbox_to_anchor=(0.03, 0.28), framealpha=0.92)
    axes[2].grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate architectural flowchart and live simulation visuals.")
    parser.add_argument("--assets-dir", type=str, default="assets", help="Target directory for generated PNGs.")
    args = parser.parse_args()

    os.makedirs(args.assets_dir, exist_ok=True)
    generate_flowchart(os.path.join(args.assets_dir, "lsso_flowchart.png"))
    generate_simulation_figure(os.path.join(args.assets_dir, "soliton_collision_sim.png"))
    print("Generated flowchart and simulation figures in", os.path.abspath(args.assets_dir))


if __name__ == "__main__":
    main()
