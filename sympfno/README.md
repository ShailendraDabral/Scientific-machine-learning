# LSSO / SympFNO: Learned Exact-Flow Splitting for Soliton-Bearing Hamiltonian PDEs

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.8%2B%20%7C%202.x-ee4c2c)

Modular reference implementation, verification gates, independent solver validation, and statistical evaluation suite for **LSSO** (*Learned Split-Step Operator*, denoted `SympFNO-S` in experiment logs).

## Scientific Evidence and Primary Links

| Resource | Link | Role |
|---|---|---|
| Manuscript (Overleaf) | https://www.overleaf.com/project/6b10e2288db46c734b577a0f | Full mathematical proofs, Proposition 1, 5-system benchmarks, and limitations |
| Reference Experiment Notebook (Kaggle) | https://www.kaggle.com/code/shail236/sympfno | Complete 5-seed Tesla T4 GPU training logs and recorded outputs |
| Repository Directory | https://github.com/ShailendraDabral/Scientific-machine-learning/tree/main/sympfno | Clean modular source code, CLI runners, and test suite |

---

## Overview and Motivation

Autoregressive neural surrogates for conservative wave equations are typically trained on short horizons ($t = 3$) and iterated much further at inference ($t = 5$ to $t = 20$). In soliton-bearing PDEs, numerical dissipation is absent: one-step errors are transported or amplified along the dynamics, causing mass and energy invariants to drift and trajectories to blow up.

**LSSO** addresses this by restricting the Hamiltonian ansatz to a translation-invariant quadratic part plus a pointwise local potential,

$$
H_\theta = H_{\mathrm{lin}} + H_{\mathrm{loc}},
$$

learning the scalar dispersion relation and local nonlinearity as small smooth MLPs (8,706 parameters for NLS-type systems; 13,059 for 1D and 2D sine-Gordon), and advancing the field via **Strang splitting** in which **both sub-flows are solved exactly**.

<p align="center">
  <img src="assets/lsso_flowchart.png" alt="LSSO exact-subflow Strang splitting architecture and structural guarantees" width="100%">
</p>

### End-to-End Experimental Pipeline

```mermaid
flowchart LR
    A["1. Reference Data<br/>Strang split-step (dt=1e-3)<br/>validated vs exact & IFRK4"] --> B["2. Two-Phase Training<br/>20k one-step + 5k 8-step unroll<br/>AdamW + cosine decay (float32)"]
    B --> C["3. Rollout Evaluation<br/>Test, Long (T=2000), OOD,<br/>Low-data & Grid Transfer"]
    C --> D["4. Structural Audits<br/>Float64 mass drift (1e-14),<br/>SNO J^T Omega J = Omega,<br/>Linear stability probe"]
    D --> E["5. Statistical Inference<br/>Exact rank permutation tests<br/>with Holm correction"]
```

---

## Step-by-Step Summary of What Was Done

### Step 1: Periodic Grid and Canonical Hamiltonian Formulation
On a periodic domain $[-20, 20)$ of length $L = 40$ in $d \in \{1, 2\}$ dimensions ($N = 256$ in 1D; $N = 64 \times 64$ in 2D) with cell volume $\Delta x^d$, canonical coordinates $(Q, P) \in \mathbb{R}^{N^d} \times \mathbb{R}^{N^d}$ evolve under:

$$
\dot{Q} = \frac{c}{\Delta x^d} \frac{\partial H_h}{\partial P}, \qquad \dot{P} = -\frac{c}{\Delta x^d} \frac{\partial H_h}{\partial Q}.
$$

Five test systems were designed to isolate distinct scientific questions:
1. **Focusing 1D NLS** ($c = \tfrac{1}{2}$, non-separable energy): $i\psi_t + \psi_{xx} + 2|\psi|^2\psi = 0$, $(Q, P) = (\operatorname{Re}\psi, \operatorname{Im}\psi)$.
2. **1D Sine-Gordon** ($c = 1$, separable energy): $u_{tt} = u_{xx} - \sin u$, $(Q, P) = (u, u_t)$.
3. **2D Sine-Gordon** ($c = 1$, 2D extension): $u_{tt} = u_{xx} + u_{yy} - \sin u$.
4. **Generalised 1D NLS** (unknown-physics discovery): $i\psi_t = \omega(-i\partial_x)\psi + \varphi(|\psi|^2)\psi$ with quartic dispersion $\omega(k) = k^2 + 0.02 k^4$ and saturable nonlinearity $\varphi(u) = -2u / (1 + 0.3 u)$.
5. **Damped 1D NLS** (outside model class): $i\psi_t + \psi_{xx} + 2|\psi|^2\psi + i\gamma\psi = 0$ ($\gamma = 0.05$), where mass decays exponentially as $M(t) = M(0)e^{-2\gamma t}$.

Each dataset splits trajectories equally into three physical families: single solitons/breathers/lumps, two-body collisions, and random smooth Fourier fields (512/64/64 train/val/test in 1D; 128/16/32 in 2D).

### Step 2: LSSO Architecture and Exact-Flow Stepping

**NLS family energy ansatz:**

$$
H_\theta(\psi) = \frac{\Delta x}{N} \sum_k \omega_\theta(k) \lvert\hat{\psi}_k\rvert^2 + \Delta x \sum_n G_\theta(\lvert\psi_n\rvert^2), \qquad G_\theta' = \varphi_\theta, \quad G_\theta(0) = 0.
$$

One Strang step of size $h = \Delta t = 0.01$ applies:

$$
\psi \leftarrow e^{-i\frac{h}{2}\varphi_\theta(\lvert\psi\rvert^2)}\psi, \qquad \hat{\psi}_k \leftarrow e^{-i h \omega_\theta(k)} \hat{\psi}_k, \qquad \psi \leftarrow e^{-i\frac{h}{2}\varphi_\theta(\lvert\psi\rvert^2)}\psi.
$$

**Sine-Gordon family energy ansatz (1D and 2D):**

$$
H_\theta(u, p) = \frac{\Delta x^d}{2 N^d}\sum_k \Big(\alpha_\theta(\lvert k\rvert)\lvert\hat{p}_k\rvert^2 + \beta_\theta(\lvert k\rvert)\lvert\hat{u}_k\rvert^2\Big) + \Delta x^d \sum_n V_\theta(u_n), \qquad V_\theta' = F_\theta,
$$

with $\alpha_\theta, \beta_\theta > 0$ enforced via softplus so $\Omega = \sqrt{\alpha_\theta \beta_\theta}$ is real. One Strang step alternates half-kicks $p \leftarrow p - \frac{h}{2}F_\theta(u)$ with the exact per-mode Fourier rotation matrix.

**Gauge-invariant identifiability:** Since shifting $\omega_\theta$ by a constant (NLS) or moving a linear term between $F_\theta$ and $\beta_\theta$ (sine-Gordon) leaves trajectories unchanged, learned physics is evaluated via gauge-invariant quantities: $\omega_\theta(k) - \omega_\theta(0)$, $\varphi_\theta(u) - \varphi_\theta(0)$, $\alpha_\theta(\beta_\theta + F_\theta'(0))$, and $F_\theta(u) - F_\theta'(0) u$.

### Step 3: Structural Guarantees (Proposition 1)
For **all** parameter values $\theta$ (trained or randomly initialized) and any step size $h > 0$:
1. **Symplectic and time-reversible:** Composition of exact Hamiltonian sub-flows ($\Phi_{\theta,h}^{-1} = \Phi_{\theta,-h}$).
2. **Unconditional linear stability:** The linear sub-flow is unitary on each Fourier mode (no step-size limit, unlike explicit Störmer–Verlet).
3. **Exact discrete mass invariance (NLS family):** Verified numerically in `float64` to $10^{-14}$ across 500 steps for both trained and random-weight models.

<p align="center">
  <img src="assets/soliton_collision_sim.png" alt="Live simulation of 1D NLS collision, SG kink-antikink collision, and Proposition 1 mass conservation" width="100%">
</p>

### Step 4: Baselines and Independent Validation
- **Nine learned baselines + classical ceiling:** Full `FNO` (~1.07M params 1D / 1.33M 2D), size-matched `FNO_S` (8.6k–13.2k), `PI-FNO` (soft invariant penalty tuned over $\lambda \in \{10^{-3},\dots,10\}$), `DeepONet` (378k), `LH-Verlet` (learned non-separable Hamiltonian + explicit Störmer–Verlet, 4.6k), `Library split-step` (polynomial basis inside exact splitting, 9–11 params), `SNO` (Makara et al., 2026 shear-map reimplementation, 521k), and `Classical split-step` (true physics at $\Delta t = 0.01$).
- **Independent solver validation:** To rule out solver bias from sharing the split-step structure with LSSO, reference trajectories for `nls_gen` and `nls_damped` were verified against an independent **4th-order Lawson integrating-factor Runge–Kutta (`ifrk4`)** solver at $\Delta t = 5\times 10^{-4}$ (worst-case relative difference $2.3\times 10^{-6}$ on generalised NLS and $6.1\times 10^{-5}$ on damped NLS).

---

## Repository Structure

```
sympfno/
├── assets/                          # Flowchart, live simulation, and recorded paper figures
├── notebooks/
│   └── sympfno_pipeline.ipynb       # Interactive walkthrough notebook
├── scripts/
│   ├── generate_visuals.py          # Generates flowchart and live soliton/conservation simulation
│   ├── run_gates.py                 # Gate 1 (exact PDE checks) & Gate 2 (integrators + SNO symplecticity)
│   ├── run_theory_check.py          # Float32 vs float64 discrete mass conservation check
│   ├── run_independent_validation.py# Standalone Lawson IFRK4 vs Strang reference validation
│   └── run_experiment.py            # Full CLI training, evaluation, and Holm-corrected statistics
├── src/sympfno/
│   ├── config.py                    # Paper/check profiles, system registry, fingerprinting
│   ├── grids.py                     # 1D/2D periodic grids and cached spectral wavenumbers
│   ├── systems.py                   # Exact solutions, IC generators, Strang solvers, PyTorch physics
│   ├── integrators.py               # Exact split-step sub-flows, Stormer-Verlet, Euler, GL quadrature
│   ├── models.py                    # LSSO, LH-Verlet, LibrarySplit, FNO1d/2d, DeepONet, SNO, ClassicalSplit
│   ├── training.py                  # Two-phase training loop, checkpointing, autoregressive rollout
│   ├── evaluation.py                # Rollout metrics, stability probe, gauge-free physics recovery
│   ├── statistics.py                # Exact Mann-Whitney permutation test, Holm step-down, LaTeX/CSV export
│   └── validation.py                # Independent Lawson IFRK4 solver and spectral resampling
├── tests/                           # Unit and smoke tests (unittest & pytest compatible)
├── CITATION.cff
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Step-by-Step Quickstart and Verification

### 1. Environment Setup
```bash
git clone https://github.com/ShailendraDabral/Scientific-machine-learning.git
cd Scientific-machine-learning/sympfno
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### 2. Run Unit & Integration Tests
```bash
python -m unittest discover -s tests -v
# or with pytest:
pytest -v
```

### 3. Run Solver & Symplecticity Verification Gates
```bash
python scripts/run_gates.py
```
Verifies exact NLS soliton, sine-Gordon breather, kink-antikink collision, 2D plane breather, damped mass-decay law, Verlet 2nd-order convergence vs Euler, PyTorch `ClassicalSplit` parity, and `SNO` float64 symplecticity ($\|J^\top \Omega J - \Omega\|_\infty \sim 10^{-15}$).

### 4. Verify Exact Discrete Mass Conservation (`float32` vs `float64`)
```bash
python scripts/run_theory_check.py --steps 500
```

### 5. Run Independent Lawson IFRK4 Reference Validation
```bash
python scripts/run_independent_validation.py --quick   # fast smoke check
python scripts/run_independent_validation.py           # full 64-trajectory, 500-step check
```

### 6. Run the Experimental Pipeline
```bash
# Fast end-to-end pipeline verification on CPU:
python scripts/run_experiment.py --profile check --systems nls sine_gordon

# Full paper benchmark (CUDA GPU recommended):
python scripts/run_experiment.py --profile paper
```

### 7. Regenerate Flowchart and Live Simulation Figures
```bash
python scripts/generate_visuals.py --assets-dir assets
```

---

## Recorded Experimental Results (5 Seeds, Tesla T4)

All numbers below are from the recorded full 5-seed run (`sympfno.ipynb` / manuscript Tables 2–4 & Section 3). Values report mean $\pm$ std across 5 training seeds of the per-seed test-set median; `Classical` is the true-physics solver at $\Delta t = 0.01$ in `float32`.

### Standard Horizon Test Error ($\text{rel } L_2$ at $t=5$; $t=3$ for 2D)

| Model | Params (1D NLS) | NLS | Sine-Gordon | Generalised NLS | Damped NLS | 2D Sine-Gordon |
|---|---:|---|---|---|---|---|
| **LSSO** | 8,706 | **0.032 $\pm$ 0.009** | 0.0147 $\pm$ 0.0011 | 0.083 $\pm$ 0.062 | 1.61 $\pm$ 0.03 | **0.021 $\pm$ 0.003** |
| **LH-Verlet** | 4,577 | 0.072 $\pm$ 0.005 | **0.0101 $\pm$ 0.0016** | -- | -- | -- |
| **Library split-step** | 9 | 0.183 $\pm$ 0.013 | 0.736 $\pm$ 0.003 | 0.145 $\pm$ 0.004 | 1.56 $\pm$ 0.02 | 0.273 $\pm$ 0.002 |
| **FNO** | 1,069,762 | 0.072 $\pm$ 0.007 | 0.0124 $\pm$ 0.0005 | 0.021 $\pm$ 0.004 | **0.053 $\pm$ 0.004** | 0.095 $\pm$ 0.020 |
| **PI-FNO** | 1,069,762 | 0.079 $\pm$ 0.006 | 0.057 $\pm$ 0.014 | **0.019 $\pm$ 0.002** | 0.068 $\pm$ 0.011 | 0.091 $\pm$ 0.018 |
| **DeepONet** | 378,242 | 3.18 $\pm$ 0.66 (23% div.) | 0.104 $\pm$ 0.006 | -- | -- | -- |
| **FNO<sub>S</sub>** (size-matched) | 8,602 | 0.81 $\pm$ 0.19 | 0.065 $\pm$ 0.011 | 1.5 $\pm$ 1.8 | 0.61 $\pm$ 0.25 | 0.90 $\pm$ 0.28 |
| **SNO** (Makara et al. 2026) | 521,094 | 1.79 $\pm$ 0.06 | 0.023 $\pm$ 0.005 | 0.82 $\pm$ 0.07 | -- | -- |
| *Classical, same step* | 0 | $1.1 \times 10^{-3}$ | $5.1 \times 10^{-5}$ | $2.7 \times 10^{-4}$ | $3.6 \times 10^{-4}$ | $5.1 \times 10^{-5}$ |

### Planned Holm-Corrected Comparison (LSSO vs FNO)

| Metric | System | LSSO (median) | FNO (median) | Holm $p_{\mathrm{H}}$ | Seed Pairs Won | Outcome |
|---|---|---|---|---|---|---|
| Error at $T$ | NLS | **0.0286** | 0.0714 | 0.040 | 100% | LSSO better |
| Error at $T$ | Sine-Gordon | 0.0143 | **0.0127** | 0.040 | 0% | FNO better |
| Error at $T$ | Generalised NLS | 0.101 | 0.0206 | 0.69 | 40% | Not significant |
| Error at $T$ | Damped NLS | 1.62 | **0.0537** | 0.040 | 0% | FNO better |
| Error at $T$ | 2D sine-Gordon | **0.0219** | 0.107 | 0.040 | 100% | LSSO better |
| Energy drift | NLS | **$4.6 \times 10^{-4}$** | $9.2 \times 10^{-3}$ | 0.032 | 100% | LSSO better |
| Energy drift | Sine-Gordon | **$9.5 \times 10^{-4}$** | $3.7 \times 10^{-3}$ | 0.032 | 100% | LSSO better |
| Energy drift | Generalised NLS | $7.4 \times 10^{-3}$ | $3.0 \times 10^{-3}$ | 0.69 | 40% | Not significant |
| Energy drift | 2D sine-Gordon | **$1.6 \times 10^{-3}$** | $1.9 \times 10^{-2}$ | 0.032 | 100% | LSSO better |

<p align="center">
  <img src="assets/nls_rollout.png" alt="NLS 500-step rollout error, energy drift, and mass drift" width="100%">
</p>

<p align="center">
  <img src="assets/nls_spacetime.png" alt="NLS two-soliton collision spacetime plot across models" width="100%">
</p>

### Key Findings and Honest Limitations

- **When exact-flow structure helps:** On NLS (non-separable) and 2D sine-Gordon, LSSO beats a ~100x larger FNO with 12–20x lower energy drift, retains bounded errors at $t = 20$ (0.132 vs 0.928), transfers zero-shot to $N \in \{128, 512\}$, generalizes well to larger-amplitude OOD solitons (0.27 vs 1.36), and reaches near-asymptotic accuracy with 16 NLS trajectories or 4 sine-Gordon trajectories.
- **SNO and non-separability:** A control experiment shows SNO matches FNO on the separable linear Schrödinger equation ($0.026\text{–}0.037$ vs $0.015\text{–}0.030$) but fails on non-separable cubic NLS ($1.72\text{–}2.01$), and increasing depth from 3 blocks (0.52M) to 8 blocks (1.39M) leaves error at $1.67\text{–}1.94$.
- **Mixed accuracy on 1D sine-Gordon:** FNO is slightly more accurate ($0.0124$ vs $0.0147$), though LSSO conserves energy 4x better and momentum 300x better.
- **Bimodal discovery on generalised NLS:** Two of five LSSO seeds reach $0.0096$ and $0.0108$ (outperforming all FNO seeds), while three converge to a dispersion error of ~4% ($0.101\text{–}0.150$). Validation loss cleanly separates good from stuck runs (3.5–4.0x gap, Spearman $\rho = 0.90\text{–}0.92$) without accessing test data.
- **Inability to model dissipation:** On damped NLS ($\gamma = 0.05$), LSSO preserves mass at $1.000$ while true mass decays to $0.607$, confirming that hard conservation is unsuitable for dissipative dynamics unless an explicit dissipative sub-flow is added.
- **Classical solver ceiling:** When the governing PDE is known, the classical split-step solver at $\Delta t = 0.01$ is 29x–411x more accurate and faster than every learned model. LSSO is intended for settings with unknown dispersion or nonlinearity, scarce trajectories, and mandatory structural invariants.

<p align="center">
  <img src="assets/discovery_diagnostic.png" alt="Generalised NLS bimodal seed diagnostic" width="49%">
  <img src="assets/damped_limits.png" alt="Damped NLS mass-decay limitation" width="49%">
</p>

---

## Citation

See [`CITATION.cff`](CITATION.cff). If you build on this code or experimental protocol, please cite the accompanying manuscript (`https://www.overleaf.com/project/6b10e2288db46c734b577a0f`) and the baseline papers referenced therein (FNO, DeepONet, SNO).

## License

MIT License — see [`LICENSE`](LICENSE).
