"""Spatial grids and cached spectral wavenumber tensors for 1D and 2D periodic domains."""

import inspect
import math
from typing import Dict, Tuple, Union
import numpy as np
import torch

_MESHGRID_HAS_INDEXING = "indexing" in inspect.signature(torch.meshgrid).parameters


def meshgrid_ij(*tensors: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    """Cross-version wrapper for PyTorch ij-indexed meshgrid (PyTorch 1.8+ and 2.x)."""
    if _MESHGRID_HAS_INDEXING:
        return torch.meshgrid(*tensors, indexing="ij")
    return torch.meshgrid(*tensors)


class Grid1D:
    """Uniform 1D periodic spatial grid on [-L/2, L/2)."""

    def __init__(self, L: float, N: int) -> None:
        self.L = float(L)
        self.N = int(N)
        self.dx = self.L / self.N
        self.x = np.arange(self.N) * self.dx - self.L / 2.0
        self.k = 2.0 * np.pi * np.fft.fftfreq(self.N, d=self.dx)
        self.kr = 2.0 * np.pi * np.fft.rfftfreq(self.N, d=self.dx)


class Grid2D:
    """Uniform 2D periodic spatial grid on [-L/2, L/2)^2."""

    def __init__(self, L: float, N: int) -> None:
        self.L = float(L)
        self.N = int(N)
        self.dx = self.L / self.N
        x = np.arange(self.N) * self.dx - self.L / 2.0
        self.X, self.Y = np.meshgrid(x, x, indexing="ij")
        k = 2.0 * np.pi * np.fft.fftfreq(self.N, d=self.dx)
        kr = 2.0 * np.pi * np.fft.rfftfreq(self.N, d=self.dx)
        self.KX, self.KY = np.meshgrid(k, kr, indexing="ij")
        self.kabs_r = np.sqrt(self.KX ** 2 + self.KY ** 2)


def make_grid(dim: int, L: float, N: int) -> Union[Grid1D, Grid2D]:
    """Instantiate a 1D or 2D periodic grid."""
    if dim == 2:
        return Grid2D(L, N)
    if dim == 1:
        return Grid1D(L, N)
    raise ValueError(f"Unsupported spatial dimension {dim}; expected 1 or 2.")


_WAVENUMBER_CACHE: Dict[Tuple, object] = {}


def wavenumbers_1d(N: int, L: float, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return cached physical wavenumbers k = 2*pi*fftfreq(N, L/N) as a PyTorch tensor."""
    key = ("1d", int(N), float(L), str(device), dtype)
    if key not in _WAVENUMBER_CACHE:
        _WAVENUMBER_CACHE[key] = 2.0 * math.pi * torch.fft.fftfreq(N, d=L / N, device=device, dtype=dtype)
    return _WAVENUMBER_CACHE[key]  # type: ignore[return-value]


def wavenumbers_2d(
    N: int, L: float, device: torch.device, dtype: torch.dtype = torch.float32
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached 2D physical wavenumber grids (KX, KY, |K|) on an NxN periodic domain."""
    key = ("2d", int(N), float(L), str(device), dtype)
    if key not in _WAVENUMBER_CACHE:
        k = wavenumbers_1d(N, L, device, dtype)
        kx, ky = meshgrid_ij(k, k)
        _WAVENUMBER_CACHE[key] = (kx, ky, torch.sqrt(kx ** 2 + ky ** 2))
    return _WAVENUMBER_CACHE[key]  # type: ignore[return-value]


def spectral_dx(f: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Compute the pseudo-spectral spatial derivative df/dx along the last axis."""
    return torch.fft.ifft(1j * k * torch.fft.fft(f, dim=-1), dim=-1)
