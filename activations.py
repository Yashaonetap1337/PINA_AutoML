"""
Custom activation functions and activation registry.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class SinActivation(nn.Module):
    """Sinusoidal activation (not included in standard torch)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


ACTIVATION_MAP: Dict[str, type] = {
    "tanh":     nn.Tanh,
    "sin":      SinActivation,
    "softplus": nn.Softplus,
}
