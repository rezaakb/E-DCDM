"""Residual-conditioned direction network used by E-DCDM."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DenseDirection2D(nn.Module):
    """Two-scale residual-conditioned dense direction with 99,737 parameters."""

    def __init__(self, channels: int = 28) -> None:
        super().__init__()
        self.first = nn.Conv2d(2, channels, 3, padding=1)
        self.upper_pre = nn.ModuleList(
            [nn.Conv2d(channels, channels, 3, padding=1) for _ in range(4)]
        )
        self.lower = nn.ModuleList(
            [nn.Conv2d(channels, channels, 3, padding=1) for _ in range(6)]
        )
        self.upper_post = nn.ModuleList(
            [nn.Conv2d(channels, channels, 3, padding=1) for _ in range(4)]
        )
        self.last = nn.Conv2d(channels, 1, 1)

    @staticmethod
    def _pair(blocks: nn.ModuleList, value: torch.Tensor) -> torch.Tensor:
        first = F.relu(blocks[0](value))
        return F.relu(blocks[1](first)) + value

    def forward(
        self, coefficient_with_boundary: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        """Return a dense direction on the residual's interior grid."""
        if coefficient_with_boundary.shape[-2:] != tuple(
            size + 2 for size in residual.shape[-2:]
        ):
            raise ValueError("coefficient must have a one-cell boundary")
        rms = residual.square().mean((1, 2)).sqrt().clamp_min(1.0e-12)
        normalized_residual = residual / rms[:, None, None]
        log_coefficient = torch.log(coefficient_with_boundary[:, 1:-1, 1:-1])
        log_coefficient -= log_coefficient.mean((1, 2), keepdim=True)
        value = self.first(torch.stack((normalized_residual, log_coefficient), dim=1))
        upper_skip = F.relu(self.upper_pre[0](value))
        value = F.relu(self.upper_pre[1](upper_skip))
        value = F.relu(self.upper_pre[2](value)) + upper_skip
        upper = F.relu(self.upper_pre[3](value))
        lower = F.avg_pool2d(upper, 2, ceil_mode=True)
        for start in (0, 2, 4):
            lower = self._pair(self.lower[start : start + 2], lower)
        value = F.interpolate(lower, size=upper.shape[-2:], mode="nearest") + upper
        for start in (0, 2):
            value = self._pair(self.upper_post[start : start + 2], value)
        return self.last(value).squeeze(1)
