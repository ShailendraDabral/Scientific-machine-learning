"""Unit tests for reference PDE solvers and independent IFRK4 validation."""

import unittest
import numpy as np

from sympfno.config import DAMPING_GAMMA
from sympfno.grids import Grid1D, Grid2D
from sympfno.systems import (
    nls_damped_simulate,
    nls_energy_np,
    nls_gen_energy_np,
    nls_gen_scale_np,
    nls_gen_simulate,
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
from sympfno.validation import validate_nls_family_independent


class TestReferenceSolvers(unittest.TestCase):
    def test_nls_exact_soliton_and_invariants(self) -> None:
        g = Grid1D(40.0, 256)
        z0 = nls_soliton(g, 0.0, 1.0, 1.5)
        q, p = nls_simulate(z0.real, z0.imag, g, 1e-3, 1, 100)
        ex = nls_soliton(g, 0.1, 1.0, 1.5)
        rel_err = np.linalg.norm(q[-1] + 1j * p[-1] - ex) / np.linalg.norm(ex)
        mass_drift = abs(nls_mass_np(q[-1], p[-1], g) - nls_mass_np(q[0], p[0], g)) / nls_mass_np(q[0], p[0], g)
        energy_drift = abs(nls_energy_np(q[-1], p[-1], g) - nls_energy_np(q[0], p[0], g)) / abs(nls_energy_np(q[0], p[0], g))
        self.assertLess(rel_err, 1e-5)
        self.assertLess(mass_drift, 1e-6)
        self.assertLess(energy_drift, 1e-5)

    def test_sg_breather_and_kink_antikink(self) -> None:
        g = Grid1D(40.0, 256)
        u0, p0 = with_velocity(lambda t: sg_breather(g, t, 0.6), 0.0)
        u, v = sg_simulate(u0, p0, g, 1e-3, 1, 500)
        ex_br = sg_breather(g, 0.5, 0.6)
        self.assertLess(np.linalg.norm(u[-1] - ex_br) / np.linalg.norm(ex_br), 1e-5)
        self.assertLess(abs(sg_energy_np(u[-1], v[-1], g) - sg_energy_np(u[0], v[0], g)) / sg_energy_np(u[0], v[0], g), 1e-5)

        u0_k, p0_k = with_velocity(lambda t: sg_kink_antikink(g, t, 0.5), -1.5)
        u_k, _ = sg_simulate(u0_k, p0_k, g, 1e-3, 1, 3000)
        ex_k = sg_kink_antikink(g, 1.5, 0.5)
        self.assertLess(np.linalg.norm(u_k[-1] - ex_k) / np.linalg.norm(ex_k), 1e-5)

    def test_generalized_and_damped_nls(self) -> None:
        g = Grid1D(40.0, 256)
        z0 = nls_soliton(g, 0.0, 1.0, 1.5)
        qg, pg = nls_gen_simulate(z0.real, z0.imag, g, 1e-3, 1, 200)
        gen_e = abs(nls_gen_energy_np(qg[-1], pg[-1], g) - nls_gen_energy_np(qg[0], pg[0], g)) / nls_gen_scale_np(qg[0], pg[0], g)
        self.assertLess(gen_e, 1e-5)

        qd, pd = nls_damped_simulate(z0.real, z0.imag, g, 1e-3, 1, 500)
        mass_ratio = nls_mass_np(qd[-1], pd[-1], g) / nls_mass_np(qd[0], pd[0], g)
        self.assertAlmostEqual(float(mass_ratio), float(np.exp(-2.0 * DAMPING_GAMMA * 0.5)), places=5)

    def test_sg2d_plane_breather(self) -> None:
        g2 = Grid2D(40.0, 64)
        w0, s0 = 0.6, np.sqrt(1.0 - 0.36)
        plane = lambda t: 4.0 * np.arctan(s0 / w0 * np.sin(w0 * t) / np.cosh(s0 * g2.X))
        u0, p0 = with_velocity(plane, 0.0)
        u, v = sg2d_simulate(u0[None], p0[None], g2, 1e-3, 1, 200)
        err = np.linalg.norm(u[-1, 0] - plane(0.2)) / np.linalg.norm(plane(0.2))
        e_drift = abs(sg2d_energy_np(u[-1], v[-1], g2) - sg2d_energy_np(u[0], v[0], g2))[0] / sg2d_energy_np(u[0], v[0], g2)[0]
        self.assertLess(err, 1e-4)
        self.assertLess(e_drift, 1e-5)

    def test_independent_ifrk4_validation_quick(self) -> None:
        res = validate_nls_family_independent(quick=True)
        self.assertLess(res["positive_control_exact_soliton"], 1e-8)
        self.assertLess(res["nls_gen"]["bound"], 1e-4)
        self.assertLess(res["nls_damped"]["bound"], 1e-4)


if __name__ == "__main__":
    unittest.main()
