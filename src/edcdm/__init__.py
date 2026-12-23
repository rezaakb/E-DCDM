"""Energy-decrease training for learned conjugate directions."""

from .model import DenseDirection2D
from .objectives import (
    normalized_line_energy_loss,
    projected_normalized_line_energy_loss,
    relative_post_step_residual_loss,
)
from .solver import (
    DirectionHistory,
    conjugacy_protect,
    conjugate_direction_step,
    dcdm_orthogonalize,
)

__all__ = [
    "DenseDirection2D",
    "DirectionHistory",
    "conjugacy_protect",
    "conjugate_direction_step",
    "dcdm_orthogonalize",
    "normalized_line_energy_loss",
    "projected_normalized_line_energy_loss",
    "relative_post_step_residual_loss",
]
