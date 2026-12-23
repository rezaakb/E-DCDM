"""Solution-free objectives for neural search directions."""

from __future__ import annotations

import torch


from .solver import DirectionHistory, Operator, _inner, conjugacy_protect


def normalized_line_energy_loss(
    direction: torch.Tensor,
    residual: torch.Tensor,
    operator: Operator,
    normalization: torch.Tensor,
    *,
    epsilon: float = 1.0e-24,
) -> torch.Tensor:
    """Return ``1 - exact line-energy decrease / fixed normalization``.

    ``normalization`` is constant with respect to the model. It balances rows
    and need not upper-bound a dense direction's achievable decrease.
    """
    applied = operator(direction)
    numerator = _inner(direction, residual).square()
    denominator = _inner(direction, applied).clamp_min(epsilon)
    return 1.0 - numerator / denominator / normalization.clamp_min(epsilon)


def relative_post_step_residual_loss(
    direction: torch.Tensor,
    residual: torch.Tensor,
    operator: Operator,
    *,
    epsilon: float = 1.0e-24,
) -> torch.Tensor:
    """Return the DCDM post-exact-line-step relative squared residual.

    This is the matched residual objective used by the paper comparator. It
    and :func:`normalized_line_energy_loss` consume one fresh operator product
    and require no numerical solution.
    """
    applied = operator(direction)
    denominator = _inner(direction, applied).clamp_min(epsilon)
    scale = _inner(direction, residual) / denominator
    expand = (slice(None),) + (None,) * (residual.ndim - 1)
    post_step = residual - scale[expand] * applied
    return _inner(post_step, post_step) / _inner(residual, residual).clamp_min(epsilon)


def projected_normalized_line_energy_loss(
    raw_direction: torch.Tensor,
    residual: torch.Tensor,
    history: DirectionHistory,
    operator: Operator,
    normalization: torch.Tensor,
    *,
    epsilon: float = 1.0e-24,
) -> torch.Tensor:
    """Train on the protected direction that will actually be deployed.

    The cached history makes protection differentiable without a new operator
    call. The sole fresh operator application is the energy denominator for
    the protected direction.
    """
    protected = conjugacy_protect(raw_direction, history)
    return normalized_line_energy_loss(
        protected, residual, operator, normalization, epsilon=epsilon
    )
