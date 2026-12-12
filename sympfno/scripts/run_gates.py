"""Verification gates for reference PDE solvers, integrators, and SNO symplecticity."""

import argparse
import numpy as np
import torch

from sympfno.config import DAMPING_GAMMA, SYSTEM_REGISTRY, build_run_config, model_dt
from sympfno.evaluation import check_sno_symplecticity
from sympfno.grids import Grid1D, Grid2D
from sympfno.integrators import hamiltonian_grads, naive_euler_step, stormer_verlet_step
from sympfno.models import ClassicalSplit
from sympfno.systems import (
    NLSPhysics,
    SGPhysics,
    nls_damped_simulate,
    nls_energy_np,
    nls_gen_energy_np,
    nls_gen_scale_np,
    nls_gen_simulate,
    nls_general_simulate,
    nls_mass_np,
    nls_simulate,
    nls_soliton,
    sg2d_energy_np,
    sg2d_simulate,
    sg_breather,
    sg_energy_np,
    sg_kink_antikink,
    sg_simulate,
    with_velocity,
)


def run_solver_gates() -> None:
    """Gate 1: Verify NumPy reference solvers against exact analytical solutions and conservation laws."""
    g = Grid1D(40.0, 256)

    z = nls_soliton(g, 0.0, 1.0, 2.0)
    q, p = nls_simulate(z.real, z.imag, g, 1e-3, 1, 200)
    nls_m = float(abs(nls_mass_np(q[-1], p[-1], g) - nls_mass_np(q[0], p[0], g)) / nls_mass_np(q[0], p[0], g))
    nls_e = float(abs(nls_energy_np(q[-1], p[-1], g) - nls_energy_np(q[0], p[0], g)) / abs(nls_energy_np(q[0], p[0], g)))

    z = nls_soliton(g, 0.0, 1.0, 1.5)
    q, p = nls_simulate(z.real, z.imag, g, 1e-3, 1, 100)
    ex = nls_soliton(g, 0.1, 1.0, 1.5)
    nls_err = float(np.linalg.norm(q[-1] + 1j * p[-1] - ex) / np.linalg.norm(ex))

    u0, p0 = with_velocity(lambda t: sg_breather(g, t, 0.6), 0.0)
    u, v = sg_simulate(u0, p0, g, 1e-3, 1, 500)
    ex_br = sg_breather(g, 0.5, 0.6)
    sg_br_err = float(np.linalg.norm(u[-1] - ex_br) / np.linalg.norm(ex_br))
    sg_e = float(abs(sg_energy_np(u[-1], v[-1], g) - sg_energy_np(u[0], v[0], g)) / sg_energy_np(u[0], v[0], g))

    u0, p0 = with_velocity(lambda t: sg_kink_antikink(g, t, 0.5), -1.5)
    u, v = sg_simulate(u0, p0, g, 1e-3, 1, 3000)
    ex_kak = sg_kink_antikink(g, 1.5, 0.5)
    sg_kak_err = float(np.linalg.norm(u[-1] - ex_kak) / np.linalg.norm(ex_kak))

    print(f"NLS  : mass drift {nls_m:.1e} | energy drift {nls_e:.1e} | soliton error {nls_err:.1e}")
    print(f"SG   : energy drift {sg_e:.1e} | breather error {sg_br_err:.1e} | kink-antikink error {sg_kak_err:.1e}")
    assert nls_m < 1e-6 and nls_e < 1e-4 and nls_err < 1e-3
    assert sg_e < 1e-4 and sg_br_err < 1e-3 and sg_kak_err < 1e-3

    # Generalised and damped NLS checks
    qa, pa = nls_simulate(z.real, z.imag, g, 1e-3, 1, 100)
    qb, pb = nls_general_simulate(z.real, z.imag, g, 1e-3, 1, 100, lambda k: k ** 2, lambda val: -2.0 * val)
    same = float(np.abs(qa - qb).max() + np.abs(pa - pb).max())
    qg, pg = nls_gen_simulate(z.real, z.imag, g, 1e-3, 1, 500)
    gen_e = float(abs(nls_gen_energy_np(qg[-1], pg[-1], g) - nls_gen_energy_np(qg[0], pg[0], g)) / nls_gen_scale_np(qg[0], pg[0], g))
    qd, pd = nls_damped_simulate(z.real, z.imag, g, 1e-3, 1, 500)
    damp_err = float(abs(nls_mass_np(qd[-1], pd[-1], g) / nls_mass_np(qd[0], pd[0], g) - np.exp(-2.0 * DAMPING_GAMMA * 0.5)))
    print(f"NLS-gen/damped: match={same:.1e} | gen energy drift={gen_e:.1e} | damped mass-law err={damp_err:.1e}")
    assert same < 1e-5 and gen_e < 1e-4 and damp_err < 1e-6

    # 2D sine-Gordon plane breather check
    g2 = Grid2D(40.0, 64)
    w0, s0 = 0.6, np.sqrt(1.0 - 0.36)
    plane = lambda t: 4.0 * np.arctan(s0 / w0 * np.sin(w0 * t) / np.cosh(s0 * g2.X))
    u0_2d, p0_2d = with_velocity(plane, 0.0)
    u2, v2 = sg2d_simulate(u0_2d[None], p0_2d[None], g2, 1e-3, 1, 500)
    sg2_err = float(np.linalg.norm(u2[-1, 0] - plane(0.5)) / np.linalg.norm(plane(0.5)))
    sg2_e = float(abs(sg2d_energy_np(u2[-1], v2[-1], g2) - sg2d_energy_np(u2[0], v2[0], g2))[0] / sg2d_energy_np(u2[0], v2[0], g2)[0])
    print(f"2D SG: plane breather error {sg2_err:.1e} | energy drift {sg2_e:.1e}")
    assert sg2_err < 1e-3 and sg2_e < 1e-4
    print("GATE 1 PASSED")


def run_integrator_gates() -> None:
    """Gate 2: Verify Verlet convergence, autograd gradients, PyTorch split-step parity, and SNO symplecticity."""
    g_n = Grid1D(40.0, 128)
    nls_phys = NLSPhysics(40.0)
    sg_phys = SGPhysics(40.0)

    def to_t(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.asarray(arr), dtype=torch.float32).unsqueeze(0)

    def run_verlet(phys, q, p, h, steps, step_fn=stormer_verlet_step):
        w = phys.weight / g_n.dx
        hs = []
        for _ in range(steps):
            q, p, h0 = step_fn(q, p, h, w, phys.energy, False)
            hs.append(float(h0.item()))
        return q, p, abs(hs[-1] - hs[0]) / abs(hs[0])

    z = nls_soliton(g_n, 0.0, 1.0, 1.0)
    def nls_err(h, tf):
        steps = int(round(tf / h))
        q, p, drift = run_verlet(nls_phys, to_t(z.real), to_t(z.imag), h, steps)
        ex = nls_soliton(g_n, steps * h, 1.0, 1.0)
        return float(np.linalg.norm((q + 1j * p)[0].numpy() - ex) / np.linalg.norm(ex)), drift

    err_main, drift_main = nls_err(1e-3, 0.1)
    err_coarse, _ = nls_err(1e-3, 0.05)
    err_fine, _ = nls_err(1e-4, 0.05)
    _, _, drift_verlet = run_verlet(nls_phys, to_t(z.real), to_t(z.imag), 1e-3, 300)
    _, _, drift_euler = run_verlet(nls_phys, to_t(z.real), to_t(z.imag), 1e-3, 300, naive_euler_step)

    u0, p0 = with_velocity(lambda t: sg_breather(g_n, t, 0.6), 0.0)
    q_sg, _, sg_drift = run_verlet(sg_phys, to_t(u0), to_t(p0), 1e-3, 200)
    ex_sg = sg_breather(g_n, 0.2, 0.6)
    sg_err = float(np.linalg.norm(q_sg[0].numpy() - ex_sg) / np.linalg.norm(ex_sg))

    torch.manual_seed(0)
    qr = torch.randn(1, 32, requires_grad=True)
    pr = torch.randn(1, 32, requires_grad=True)
    dq, _, _ = hamiltonian_grads(qr, pr, sg_phys.energy, False)
    qp, qm = qr.detach().clone(), qr.detach().clone()
    qp[0, 5] += 1e-3
    qm[0, 5] -= 1e-3
    fd = float(((sg_phys.energy(qp, pr.detach()) - sg_phys.energy(qm, pr.detach())) / 2e-3).item())
    grad_err = abs(float(dq[0, 5].item()) - fd) / abs(fd)

    print(
        f"Verlet NLS: err={err_main:.1e} | conv_ratio={err_coarse / err_fine:.1f} | "
        f"Verlet drift={drift_verlet:.1e} vs Euler={drift_euler:.1e}"
    )
    print(f"Verlet SG : err={sg_err:.1e} | drift={sg_drift:.1e} | autograd vs FD={grad_err:.1e}")
    assert err_main < 1e-3 and drift_main < 1e-3 and err_fine < err_coarse / 5.0 and drift_verlet < drift_euler
    assert sg_err < 1e-3 and sg_drift < 1e-3 and grad_err < 2e-2

    # Check PyTorch ClassicalSplit matches NumPy reference on all 5 systems
    cfg = build_run_config("check")
    dt = model_dt(cfg)
    for sys_name in SYSTEM_REGISTRY:
        grid = Grid2D(cfg["L"], 32) if SYSTEM_REGISTRY[sys_name]["dim"] == 2 else Grid1D(cfg["L"], 64)
        from sympfno.systems import SYSDEF
        q0_np, p0_np, _ = SYSDEF[sys_name]["ics"](grid, 3, np.random.default_rng(0), False)
        q_np, p_np = SYSDEF[sys_name]["simulate"](q0_np, p0_np, grid, cfg["solver_dt"], cfg["save_every"], 5)
        ref = ClassicalSplit(sys_name, dt, cfg["save_every"], L=cfg["L"])
        qx, px = torch.from_numpy(q0_np).float(), torch.from_numpy(p0_np).float()
        with torch.no_grad():
            for _ in range(5):
                qx, px = ref.step(qx, px)
        num = torch.sqrt(((qx - torch.from_numpy(q_np[-1])) ** 2 + (px - torch.from_numpy(p_np[-1])) ** 2).flatten(1).sum(-1))
        den = torch.sqrt((torch.from_numpy(q_np[-1]) ** 2 + torch.from_numpy(p_np[-1]) ** 2).flatten(1).sum(-1))
        rel = float((num / den).max().item())
        assert rel < 1e-4, f"ClassicalSplit mismatch on {sys_name}: {rel}"

    # Verify SNO symplecticity in float64
    for nd in (1, 2):
        symp_err, move = check_sno_symplecticity(nd, n_grid=6 if nd == 2 else 8)
        print(f"SNO ({nd}D) float64 symplecticity: max |J^T Omega J - Omega| = {symp_err:.1e} (step move={move:.2f})")
        assert symp_err < 1e-10 and move > 1e-3
    print("GATE 2 PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run solver, integrator, and symplecticity verification gates.")
    parser.parse_args()
    run_solver_gates()
    run_integrator_gates()


if __name__ == "__main__":
    main()
