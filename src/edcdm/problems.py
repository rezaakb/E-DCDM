"""The primary Darcy and screened-Poisson Dirichlet discretizations."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def darcy_faces(coefficient: torch.Tensor) -> tuple[torch.Tensor, ...]:
    center = coefficient[..., 1:-1, 1:-1]
    neighbors = (
        coefficient[..., 2:, 1:-1],
        coefficient[..., :-2, 1:-1],
        coefficient[..., 1:-1, 2:],
        coefficient[..., 1:-1, :-2],
    )
    return tuple(2.0 * center * neighbor / (center + neighbor) for neighbor in neighbors)


def apply_operator(
    problem: str, value: torch.Tensor, coefficient: torch.Tensor
) -> torch.Tensor:
    """Apply A to interior values, with zero exterior solution.

    Darcy coefficients include boundary nodes. Screened-Poisson coefficients
    are the interior potential 25+100*m. Grid spacing is 1/(H+1).
    """
    if value.ndim != 3 or value.shape[-1] != value.shape[-2]:
        raise ValueError("value must have shape [batch, H, H]")
    full = F.pad(value, (1, 1, 1, 1))
    scale = float((value.shape[-1] + 1) ** 2)
    east, west = full[..., 2:, 1:-1], full[..., :-2, 1:-1]
    north, south = full[..., 1:-1, 2:], full[..., 1:-1, :-2]
    if problem == "darcy":
        if coefficient.shape != full.shape:
            raise ValueError("Darcy coefficients must include boundary nodes")
        e, w, n, s = darcy_faces(coefficient)
        return scale * ((e + w + n + s) * value - e * east - w * west - n * north - s * south)
    if problem == "screened-poisson":
        if coefficient.shape != value.shape:
            raise ValueError("potential must match the interior grid")
        return scale * (4.0 * value - east - west - north - south) + coefficient * value
    raise ValueError(problem)


def model_coefficient(problem: str, coefficient: torch.Tensor) -> torch.Tensor:
    if problem == "darcy":
        return coefficient.float()
    if problem == "screened-poisson":
        return F.pad(coefficient, (1, 1, 1, 1), mode="replicate").float()
    raise ValueError(problem)


def diagonal(problem: str, coefficient: torch.Tensor) -> torch.Tensor:
    if problem == "darcy":
        return float((coefficient.shape[-1] - 1) ** 2) * sum(darcy_faces(coefficient))
    if problem == "screened-poisson":
        return 4.0 * float((coefficient.shape[-1] + 1) ** 2) + coefficient
    raise ValueError(problem)


@torch.no_grad()
def reference_solve(
    problem: str,
    coefficient: torch.Tensor,
    rhs: torch.Tensor,
    *,
    rtol: float = 1e-12,
    max_steps: int = 20000,
):
    """Float64 Jacobi-PCG with a true-residual certificate, including zero RHS."""
    if rhs.dtype != torch.float64 or coefficient.dtype != torch.float64:
        raise ValueError("reference generation requires float64")
    if not 0 < rtol < 1 or max_steps < 1:
        raise ValueError("invalid tolerance or iteration budget")
    if not torch.isfinite(rhs).all() or not torch.isfinite(coefficient).all():
        raise ValueError("nonfinite PDE inputs")
    if torch.any(coefficient <= 0):
        raise ValueError("positive coefficients/potentials required")

    def inner(a, b):
        return (a * b).flatten(1).sum(1)

    norm = torch.linalg.vector_norm(rhs.flatten(1), dim=1)
    nonzero = norm > 0
    norm = torch.where(nonzero, norm, torch.ones_like(norm))
    x, residual = torch.zeros_like(rhs), rhs.clone()
    diag = diagonal(problem, coefficient)
    z = residual / diag
    direction, rz = z.clone(), inner(residual, z)
    active = nonzero.clone()
    for _ in range(max_steps):
        if not active.any():
            break
        applied = apply_operator(problem, direction, coefficient)
        denominator = inner(direction, applied)
        if torch.any(active & ((denominator <= 0) | ~torch.isfinite(denominator))):
            raise FloatingPointError("reference PCG lost positive curvature")
        safe_denominator = torch.where(active, denominator, torch.ones_like(denominator))
        alpha = torch.where(active, rz / safe_denominator, torch.zeros_like(rz))
        x += alpha[:, None, None] * direction
        residual -= alpha[:, None, None] * applied
        active &= torch.linalg.vector_norm(residual.flatten(1), dim=1) / norm > rtol
        z = residual / diag
        next_rz = inner(residual, z)
        beta = torch.where(active, next_rz / torch.where(active, rz, 1.0), 0.0)
        direction = torch.where(active[:, None, None], z + beta[:, None, None] * direction, 0.0)
        rz = next_rz
    certificate = (
        torch.linalg.vector_norm(
            (rhs - apply_operator(problem, x, coefficient)).flatten(1), dim=1
        )
        / norm
    )
    if not torch.isfinite(certificate).all() or torch.any(certificate > max(20 * rtol, 1e-11)):
        raise RuntimeError("reference solution failed its true-residual certificate")
    return x, certificate
