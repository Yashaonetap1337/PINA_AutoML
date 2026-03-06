"""
Search space definition and model builder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from optuna.trial import Trial
from pina.model import FeedForward

from activations import ACTIVATION_MAP


@dataclass
class SearchSpace:
    """Hyperparameters searched by Optuna."""
    n_layers_min: int = 2
    n_layers_max: int = 8
    n_neurons_min: int = 20
    n_neurons_max: int = 128
    activations: List[str] = field(default_factory=lambda: ["tanh", "sin", "softplus"])
    optimizers: List[str] = field(default_factory=lambda: ["adam"])
    epochs_min: int = 500
    epochs_max: int = 1000


def build_model(
    trial: Trial,
    search_space: SearchSpace,
    input_dim: int = 2,
    output_dim: int = 1,
) -> Tuple[FeedForward, Dict]:
    """Build a FeedForward model from Optuna trial parameters."""
    n_layers  = trial.suggest_int("n_layers",  search_space.n_layers_min,
                                               search_space.n_layers_max)
    n_neurons = trial.suggest_int("n_neurons", search_space.n_neurons_min,
                                               search_space.n_neurons_max, step=4)
    activation = trial.suggest_categorical("activation", search_space.activations)
    optimizer  = trial.suggest_categorical("optimizer",  search_space.optimizers)
    epochs     = trial.suggest_int("epochs",   search_space.epochs_min,
                                               search_space.epochs_max, step=100)

    model = FeedForward(
        input_dimensions=input_dim,
        output_dimensions=output_dim,
        layers=[n_neurons] * n_layers,
        func=ACTIVATION_MAP[activation],
    )

    params = {
        "n_layers":     n_layers,
        "n_neurons":    n_neurons,
        "activation":   activation,
        "optimizer":    optimizer,
        "epochs":       epochs,
        "total_params": sum(p.numel() for p in model.parameters()),
    }
    return model, params
