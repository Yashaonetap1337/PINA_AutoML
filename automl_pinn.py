"""
AutoML for Physics-Informed Neural Networks (PINN) — v2
=======================================================
Changes from v1:
  - Problem-specific search spaces derived from first-run results.
    Each PDE type gets a search space tuned to its known failure modes.
  - Hyperbolic problems: search_fourier=True, search_causal=True, sin bias.
  - --use_generic flag bypasses problem-specific spaces (for ablation).
"""

from __future__ import annotations

import os

# Сбрасываем переменные distributed-окружения кластера (SLURM и др.)
# до импорта Lightning/PINA. Без этого Lightning видит cluster env vars
# и пытается инициализировать DDP между всеми параллельными процессами.
for _var in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "NODE_RANK",
             "SLURM_NTASKS", "SLURM_PROCID", "SLURM_LOCALID",
             "SLURM_NODEID", "TORCHELASTIC_RESTART_COUNT",
             "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE"):
    os.environ.pop(_var, None)

import argparse
import logging

import optuna

from model import SearchSpace
from problems import PROBLEM_REGISTRY
from study import StudyConfig, run_study

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("automl_pinn")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ──────────────────────────────────────────────────────────────────────────────
#  Problem-specific search spaces
#  Based on diagnostics from first 30-trial run (analysis_results.csv)
# ──────────────────────────────────────────────────────────────────────────────

PROBLEM_SEARCH_SPACES = {

    # Elliptic — sin dominates for poisson, tanh for laplace.
    # Both converge well; expand neuron range slightly, add lhs sampling.
    "poisson": SearchSpace(
        n_layers_min=2, n_layers_max=4,
        n_neurons_min=64, n_neurons_max=128,
        activations=["sin"],                   # sin dominates strongly
        optimizers=["adam"],
        epochs_min=700, epochs_max=1000,
        collocation_modes=["random", "lh"],
        search_lbfgs=True,
    ),
    "laplace": SearchSpace(
        n_layers_min=3, n_layers_max=5,
        n_neurons_min=64, n_neurons_max=128,
        activations=["tanh"],                  # tanh dominates strongly
        optimizers=["adam", "adamw"],
        epochs_min=600, epochs_max=1000,
        collocation_modes=["random", "lh"],
        search_lbfgs=True,
    ),

    # Parabolic — heat and burgers converge well with right activation.
    # Allen-Cahn is stuck: use lhs for better interface coverage.
    "burgers": SearchSpace(
        n_layers_min=3, n_layers_max=6,
        n_neurons_min=64, n_neurons_max=128,
        activations=["softplus"],              # softplus dominates strongly
        optimizers=["adam", "adamw"],
        epochs_min=700, epochs_max=1000,
        collocation_modes=["random", "lh"],
        search_lbfgs=True,
    ),
    "heat": SearchSpace(
        n_layers_min=4, n_layers_max=6,
        n_neurons_min=80, n_neurons_max=128,
        activations=["tanh"],                  # tanh dominates strongly
        optimizers=["adam", "adamw"],
        epochs_min=700, epochs_max=1000,
        collocation_modes=["random", "lh"],
        search_lbfgs=True,
    ),
    "allen_cahn": SearchSpace(
        n_layers_min=3, n_layers_max=6,
        n_neurons_min=64, n_neurons_max=128,
        activations=["tanh", "softplus"],
        optimizers=["adam", "adamw"],
        epochs_min=800, epochs_max=1000,
        collocation_modes=["random", "lh"],
        search_fourier=False,
        search_causal=True,
        search_lbfgs=True,
    ),

    # Hyperbolic — wave converges with sin; advection fails completely.
    # Both need Fourier features and causal weighting.
    "wave": SearchSpace(
        n_layers_min=2, n_layers_max=4,
        n_neurons_min=64, n_neurons_max=128,
        activations=["sin"],                   # sin strongly preferred
        optimizers=["adam"],
        epochs_min=800, epochs_max=1000,
        collocation_modes=["random", "lh"],
        search_fourier=True,                   # Fourier features for oscillatory solution
        search_causal=True,
        search_lbfgs=True,
    ),
    "advection": SearchSpace(
        n_layers_min=2, n_layers_max=5,
        n_neurons_min=64, n_neurons_max=128,
        activations=["sin", "tanh"],
        optimizers=["adam", "adamw"],
        epochs_min=800, epochs_max=1000,
        collocation_modes=["random", "lh"],
        search_fourier=True,                   # CRITICAL: Fourier for transport
        search_causal=True,
        search_lbfgs=True,
    ),
}

# Generic space used with --use_generic or for problems not in the map
GENERIC_SPACE = SearchSpace(
    n_layers_min=2,   n_layers_max=10,
    n_neurons_min=32, n_neurons_max=256,
    activations=["tanh", "sin", "softplus"],
    optimizers=["adam", "adamw"],
    epochs_min=500,   epochs_max=1000,
    collocation_modes=["random", "lh"],
    search_fourier=True,
    search_causal=True,
    search_lbfgs=True,
)


def main() -> None:
    available = list(PROBLEM_REGISTRY.keys())
    parser = argparse.ArgumentParser(description="AutoML PINN v2 — hyperparameter search")
    parser.add_argument("--problem",     type=str, default="burgers", choices=available)
    parser.add_argument("--n_trials",    type=int, default=50)
    parser.add_argument("--storage",     type=str, default=None)
    parser.add_argument("--use_generic", action="store_true", default=True,
                        help="Use generic search space (default: True for fair comparison)")
    parser.add_argument("--problem_specific", action="store_true", default=False,
                        help="Use problem-specific search space instead of generic")
    args = parser.parse_args()

    if args.storage is None:
        args.storage = f"sqlite:///logs/{args.problem}/optuna.db"

    entry = PROBLEM_REGISTRY[args.problem]

    if args.problem_specific:
        space = PROBLEM_SEARCH_SPACES.get(args.problem, GENERIC_SPACE)
        logger.info("Using PROBLEM-SPECIFIC search space for '%s'", args.problem)
    else:
        space = GENERIC_SPACE
        logger.info("Using GENERIC search space")

    version = "v3_generic" if (args.use_generic or not args.problem_specific) else "v3_specific"
    cfg = StudyConfig(
        study_name=f"automl_pinn_{version}_{args.problem}",
        n_trials=args.n_trials,
        n_jobs=1,
        storage=args.storage,
        sampler="tpe",
        pruner="median",
    )

    logger.info("Problem: %s (%s) | space: %s | trials: %d",
                args.problem, entry["type"], version, args.n_trials)
    run_study(
        study_cfg=cfg,
        problem_cls=entry["cls"],
        problem_name=args.problem,
        search_space=space,
        problem_kwargs=entry["kwargs"],
    )


if __name__ == "__main__":
    main()