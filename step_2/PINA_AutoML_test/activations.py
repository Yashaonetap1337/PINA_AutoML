"""
Custom activation functions and activation registry.
=====================================================
Extended in M2 with activations relevant to PINN training:
  - tanh       : the PINN default (smooth, infinitely differentiable)
  - sin        : sinusoidal (SIREN-style); good for high-frequency targets
  - softplus   : smooth ReLU; sometimes helps stiff problems
  - silu/swish : x*sigmoid(x); smooth, works well for reaction-type PDEs
  - gelu       : smooth, occasionally competitive

`sin` here is plain torch.sin(x). For a SIREN-style frequency-scaled variant
(sin(omega0 * x)) the omega0 factor is applied INSIDE the model builder via a
Fourier embedding / first-layer scaling, not baked into the activation, so the
activation map stays a simple {name: nn.Module subclass} registry that PINA's
FeedForward(func=...) expects.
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
    "silu":     nn.SiLU,      # aka swish
    "gelu":     nn.GELU,
}

# Activations grouped by what they tend to suit — consumed by the feature
# router (feature_router.py) to narrow the activation choice per PDE type.
ACTIVATION_GROUPS = {
    "smooth":         ["tanh", "softplus", "silu", "gelu"],
    "high_frequency": ["sin", "tanh"],
    "reaction":       ["tanh", "silu", "softplus"],
}
