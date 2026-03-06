"""
AutoML for Physics-Informed Neural Networks (PINN)
===================================================
Entry point: integrates PINA + Optuna for automatic PINN hyperparameter search.

Usage:
    python automl_pinn.py --problem burgers --n_trials 30
    python automl_pinn.py --problem poisson --n_trials 50

Available problems (see problems.py):
    Elliptic:    poisson, laplace
    Parabolic:   burgers, heat, allen_cahn
    Hyperbolic:  wave, advection

Project structure:
    activations.py  - custom activation functions
    problems.py     - PDE problem definitions + registry
    model.py        - search space + model builder
    objective.py    - Optuna objective + validation metrics
    study.py        - Optuna study runner + logging
    automl_pinn.py  - CLI entry point (this file)
"""

from __future__ import annotations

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


def main() -> None:
    available = list(PROBLEM_REGISTRY.keys())
    parser = argparse.ArgumentParser(description="AutoML PINN — hyperparameter search")
    parser.add_argument(
        "--problem", type=str, default="burgers",
        choices=available,
        help=f"PDE problem to solve (default: burgers). Available: {available}",
    )
    parser.add_argument("--n_trials", type=int, default=30)
    parser.add_argument("--storage", type=str, default=None)
    args = parser.parse_args()

    if args.storage is None:
        args.storage = f"sqlite:///logs/{args.problem}/optuna.db"

    entry = PROBLEM_REGISTRY[args.problem]
    problem_cls    = entry["cls"]
    problem_kwargs = entry["kwargs"]

    space = SearchSpace(
        n_layers_min=2,   n_layers_max=6,
        n_neurons_min=32, n_neurons_max=128,
        activations=["tanh", "sin", "softplus"],
        optimizers=["adam"],
        epochs_min=500,   epochs_max=1000,
    )

    cfg = StudyConfig(
        study_name=f"automl_pinn_{args.problem}",
        n_trials=args.n_trials,
        n_jobs=1,
        storage=args.storage,
        sampler="tpe",
        pruner="median",
    )

    logger.info("Problem: %s (%s)", args.problem, entry["type"])

    run_study(
        study_cfg=cfg,
        problem_cls=problem_cls,
        problem_name=args.problem,
        search_space=space,
        problem_kwargs=problem_kwargs,
    )


if __name__ == "__main__":
    main()
