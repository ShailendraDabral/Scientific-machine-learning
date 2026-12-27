# Scientific Machine Learning

Research projects, implementations, and interactive laboratories exploring physics-informed and structure-preserving machine learning.

## Projects

| Project | Summary | Links |
|---|---|---|
| [`PIDM-DP-Chaos-Lorenz`](PIDM-DP-Chaos-Lorenz/) | Physics-Informed Diffusion Model with differentiable Dormand–Prince (RK45) integration residual on Lorenz-63 (`arXiv:2605.26619`). | [arXiv:2605.26619](https://arxiv.org/abs/2605.26619) · [Notebook](PIDM-DP-Chaos-Lorenz/notebooks/pidm_dp_lorenz63.ipynb) |
| [`sympfno`](sympfno/) | Modular implementation and verification suite for LSSO / SympFNO (*Learned Exact-Flow Splitting for Soliton-Bearing Hamiltonian PDEs*) using Strang splitting across 5 wave systems. | [Directory](sympfno/) |
| [`chaoslab`](chaoslab/) | Browser-based interactive chaotic systems & numerical integration lab (6 dynamical systems, 5 integrators including symplectic Euler & Störmer–Verlet, Lyapunov exponents, Poincaré sections). | [Live Demo](https://shailendradabral.github.io/Scientific-machine-learning/chaoslab/) |
| [`neuralphysics`](neuralphysics/) | Interactive PINN and neural operator (DeepONet, FNO, PINO) lab with PyTorch + FastAPI backend and self-contained browser replay demo. | [Live Demo](https://shailendradabral.github.io/Scientific-machine-learning/neuralphysics/demo/) |

*Note:* The compiled static web demo bundles under `chaoslab/dist/` and `neuralphysics/demo/` are marked as `linguist-vendored` in `.gitattributes` so repository language statistics reflect the underlying Python/notebook and source code. Each subproject includes its own `LICENSE`.
