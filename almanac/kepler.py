"""Kepler's equation, vectorised over whatever shape you throw at it."""

import math

import torch

TWO_PI = 2.0 * math.pi


def wrap_angle(x: torch.Tensor) -> torch.Tensor:
    """Map angles to [-pi, pi)."""
    return torch.remainder(x + math.pi, TWO_PI) - math.pi


def solve_kepler(M: torch.Tensor, e: torch.Tensor, iters: int = 6) -> torch.Tensor:
    """Eccentric anomaly E with E - e sin E = M.

    Danby's starting guess plus Halley steps. Six steps reach float64 round-off
    for every e < 0.995 we have tried (see tests), and a fixed count keeps the
    whole thing branch-free on the GPU. The returned E sits on the branch of M
    wrapped to [-pi, pi), which is all the orbit model needs since it only uses
    cos E and sin E.
    """
    M = wrap_angle(M)
    e = torch.as_tensor(e, dtype=M.dtype, device=M.device)
    E = M + 0.85 * e * torch.sign(M)
    for _ in range(iters):
        s, c = torch.sin(E), torch.cos(E)
        f0 = E - e * s - M
        f1 = 1.0 - e * c
        f2 = e * s
        E = E - f0 / (f1 - 0.5 * f0 * f2 / f1)
    return E


def orbit_xy(M: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Elliptical rectangular coordinates X = cos E - e, Y = sqrt(1-e^2) sin E."""
    E = solve_kepler(M, e)
    e = torch.as_tensor(e, dtype=E.dtype, device=E.device)
    return torch.cos(E) - e, torch.sqrt(1.0 - e * e) * torch.sin(E)
