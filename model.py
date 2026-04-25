"""
Search space definition and model builder — v2
===============================================
Changes from v1:
  - FourierFeedForward: Fourier feature embedding before the MLP.
    Helps oscillatory/transport problems (wave, advection) by giving
    the network spectral inductive bias.
  - Extended SearchSpace: collocation_modes, use_fourier,
    causal_weight, optimizers now includes adamw.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from optuna.trial import Trial
from pina.model import FeedForward

from activations import ACTIVATION_MAP


# ──────────────────────────────────────────────────────────────────────────────
#  Fourier feature embedding
# ──────────────────────────────────────────────────────────────────────────────

class FourierFeedForward(nn.Module):
    """
    Input → Fourier features → standard MLP.

    Given input dimension d, produces 2*d*n_freq sinusoidal features:
        [sin(2π * k * x_i), cos(2π * k * x_i)]  for k in 1..n_freq, i in 1..d

    These are concatenated with the original input and passed to FeedForward.
    This gives the network spectral inductive bias for oscillatory solutions —
    critical for wave and advection problems.
    """

    def __init__(
        self,
        input_dimensions: int,
        output_dimensions: int,
        layers: List[int],
        func: type,
        n_freq: int = 3,
    ) -> None:
        super().__init__()
        self.n_freq = n_freq
        self.input_dimensions = input_dimensions
        fourier_dim = 2 * input_dimensions * n_freq
        self.mlp = FeedForward(
            input_dimensions=input_dimensions + fourier_dim,
            output_dimensions=output_dimensions,
            layers=layers,
            func=func,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for k in range(1, self.n_freq + 1):
            features.append(torch.sin(2.0 * math.pi * k * x))
            features.append(torch.cos(2.0 * math.pi * k * x))
        x_aug = torch.cat(features, dim=-1)
        return self.mlp(x_aug)


# ──────────────────────────────────────────────────────────────────────────────
#  Search space
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SearchSpace:
    """Hyperparameters searched by Optuna."""
    # Architecture
    n_layers_min: int = 2
    n_layers_max: int = 6
    n_neurons_min: int = 32
    n_neurons_max: int = 128
    activations: List[str] = field(default_factory=lambda: ["tanh", "sin", "softplus"])

    # Optimizer
    optimizers: List[str] = field(default_factory=lambda: ["adam", "adamw"])

    # Training length
    epochs_min: int = 500
    epochs_max: int = 1000

    # Collocation sampling
    collocation_modes: List[str] = field(default_factory=lambda: ["random", "lh"])

    # Fourier embedding — True means Optuna will decide
    search_fourier: bool = False

    # Causal weight for time-dependent problems.
    # If > 0, PDE residual at time t is multiplied by exp(-causal_eps * t).
    # This forces the network to first satisfy early times before later ones.
    search_causal: bool = False
    search_lbfgs:  bool = False


# ──────────────────────────────────────────────────────────────────────────────
#  Model builder
# ──────────────────────────────────────────────────────────────────────────────

def build_model(
    trial: Trial,
    search_space: SearchSpace,
    input_dim: int = 2,
    output_dim: int = 1,
    is_time_dependent: bool = False,
    problem_name: str = "unknown",
) -> Tuple[nn.Module, Dict]:
    """Build a model from Optuna trial parameters."""

    n_layers  = trial.suggest_int("n_layers",  search_space.n_layers_min,
                                               search_space.n_layers_max)
    n_neurons = trial.suggest_int("n_neurons", search_space.n_neurons_min,
                                               search_space.n_neurons_max, step=4)
    activation = trial.suggest_categorical("activation", search_space.activations)
    optimizer  = trial.suggest_categorical("optimizer",  search_space.optimizers)
    epochs     = trial.suggest_int("epochs",   search_space.epochs_min,
                                               search_space.epochs_max, step=100)
    colloc_mode = trial.suggest_categorical("colloc_mode", search_space.collocation_modes)

    # Fourier embedding — строки вместо bool: Optuna надёжнее
    # сериализует строковые категории чем булевы значения.
    if search_space.search_fourier:
        use_fourier = trial.suggest_categorical("use_fourier", ["yes", "no"]) == "yes"
    else:
        use_fourier = False

    # Causal weight
    causal_eps = 0.0
    if search_space.search_causal and is_time_dependent:
        causal_eps = trial.suggest_float("causal_eps", 1e-3, 5.0, log=True)

    # L-BFGS двухфазное обучение: Adam (changing_point доля эпох) → L-BFGS
    use_lbfgs = False
    changing_point = 0.7
    lbfgs_lr = 0.1
    if search_space.search_lbfgs:
        use_lbfgs = trial.suggest_categorical("use_lbfgs", ["yes", "no"]) == "yes"
        if use_lbfgs:
            changing_point = trial.suggest_float("changing_point", 0.5, 0.9)
            lbfgs_lr = trial.suggest_float("lbfgs_lr", 0.01, 1.0, log=True)

    act_cls = ACTIVATION_MAP[activation]
    layers  = [n_neurons] * n_layers

    if use_fourier:
        model = FourierFeedForward(
            input_dimensions=input_dim,
            output_dimensions=output_dim,
            layers=layers,
            func=act_cls,
            n_freq=3,
        )
    else:
        model = FeedForward(
            input_dimensions=input_dim,
            output_dimensions=output_dim,
            layers=layers,
            func=act_cls,
        )

    params = {
        "n_layers":        n_layers,
        "n_neurons":       n_neurons,
        "activation":      activation,
        "optimizer":       optimizer,
        "epochs":          epochs,
        "colloc_mode":     colloc_mode,
        "use_fourier":     use_fourier,
        "causal_eps":      causal_eps,
        "use_lbfgs":       use_lbfgs,
        "changing_point":  changing_point,
        "lbfgs_lr":        lbfgs_lr,
        "total_params":    sum(p.numel() for p in model.parameters()),
    }
    return model, params