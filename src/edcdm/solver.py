"""Full-memory learned conjugate directions and exact line updates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


Operator = Callable[[torch.Tensor], torch.Tensor]


def _inner(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return (left * right).flatten(1).sum(1)


@dataclass(frozen=True)
class DirectionHistory:
    """Full-memory directions and their already cached operator images."""

    directions: tuple[torch.Tensor, ...]
    applied_directions: tuple[torch.Tensor, ...]

    def __post_init__(self) -> None:
        if len(self.directions) != len(self.applied_directions):
            raise ValueError("directions and images must have equal length")


def conjugacy_protect(direction: torch.Tensor, history: DirectionHistory) -> torch.Tensor:
    """Remove the A-projection onto history without a new operator action."""
    if not history.directions:
        return direction.clone()
    directions = torch.stack(history.directions, dim=1)
    applied = torch.stack(history.applied_directions, dim=1)
    gram = torch.einsum("bk...,bl...->bkl", directions, applied)
    right = torch.einsum("bk...,b...->bk", applied, direction)
    # Full-memory directions are independent in exact arithmetic. In finite
    # precision they can become nearly dependent; a Hermitian pseudoinverse
    # projects onto the numerically retained span instead of failing.
    coefficients = torch.einsum("bkl,bl->bk", torch.linalg.pinv(gram, hermitian=True), right)
    protected = direction - torch.einsum("bk,bk...->b...", coefficients, directions)
    if not torch.isfinite(protected).all():
        raise FloatingPointError("non-finite protected direction")
    return protected


def dcdm_orthogonalize(direction: torch.Tensor, history: DirectionHistory) -> torch.Tensor:
    """Apply the sequential full-memory recurrence used in the experiments.

    Previously produced directions are A-conjugate by construction, making
    this diagonal specialization algebraically equivalent to the Gram solve in
    :func:`conjugacy_protect` in exact arithmetic.
    """
    protected = direction.clone()
    for previous, applied_previous in zip(
        history.directions, history.applied_directions, strict=True
    ):
        denominator = _inner(previous, applied_previous)
        if torch.any(~torch.isfinite(denominator) | (denominator <= 1.0e-24)):
            raise FloatingPointError("history direction has nonpositive curvature")
        coefficient = _inner(protected, applied_previous) / denominator
        expand = (slice(None),) + (None,) * (protected.ndim - 1)
        protected = protected - coefficient[expand] * previous
    if not torch.isfinite(protected).all():
        raise FloatingPointError("non-finite orthogonalized direction")
    return protected


def conjugate_direction_step(
    value: torch.Tensor,
    residual: torch.Tensor,
    neural_direction: torch.Tensor,
    history: DirectionHistory,
    operator: Operator,
) -> tuple[torch.Tensor, torch.Tensor, DirectionHistory, torch.Tensor]:
    """Run one full-memory learned conjugate-direction step.

    The returned history contains the protected direction and its already
    computed operator image, so each call spends exactly one new operator
    action. Reusing this function with an energy-trained network implements
    E-DCDM; using a residual-trained network gives the matched comparator.
    """
    protected = dcdm_orthogonalize(neural_direction, history)
    applied = operator(protected)
    denominator = _inner(protected, applied)
    if torch.any(~torch.isfinite(denominator) | (denominator <= 1.0e-24)):
        raise FloatingPointError("direction has nonpositive curvature")
    numerator = _inner(protected, residual)
    scale = numerator / denominator
    expand = (slice(None),) + (None,) * (value.ndim - 1)
    updated_history = DirectionHistory(
        history.directions + (protected,),
        history.applied_directions + (applied,),
    )
    return (
        value + scale[expand] * protected,
        residual - scale[expand] * applied,
        updated_history,
        numerator.square() / denominator,
    )
