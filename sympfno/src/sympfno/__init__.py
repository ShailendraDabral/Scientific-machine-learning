"""
sympfno: Learned exact-flow splitting (LSSO) for soliton-bearing Hamiltonian PDEs.
"""

from .config import (
    DAMPING_GAMMA,
    GEN_NLS_PARAMS,
    MODEL_LABELS,
    PROFILES,
    SYSTEM_LABELS,
    SYSTEM_REGISTRY,
    build_run_config,
)
from .grids import Grid1D, Grid2D, make_grid, wavenumbers_1d, wavenumbers_2d
from .models import (
    ClassicalSplit,
    DeepONet,
    FNO1d,
    FNO2d,
    LHVerlet,
    LSSOSplit,
    SNO,
    build_model,
    count_parameters,
)

__all__ = [
    "DAMPING_GAMMA",
    "GEN_NLS_PARAMS",
    "MODEL_LABELS",
    "PROFILES",
    "SYSTEM_LABELS",
    "SYSTEM_REGISTRY",
    "build_run_config",
    "Grid1D",
    "Grid2D",
    "make_grid",
    "wavenumbers_1d",
    "wavenumbers_2d",
    "ClassicalSplit",
    "DeepONet",
    "FNO1d",
    "FNO2d",
    "LHVerlet",
    "LSSOSplit",
    "SNO",
    "build_model",
    "count_parameters",
]
