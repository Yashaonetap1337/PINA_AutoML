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
    parser.add_argument(
        "--mode", type=str, default="extended",
        choices=["baseline", "extended", "pde_aware"],
        help="Search-space mode: 'baseline' = original narrow M1 space "
             "(vanilla AutoML); 'extended' = full M2 space; "
             "'pde_aware' = extended space narrowed by the feature router.",
    )
    parser.add_argument(
        "--dev", action="store_true",
        help="Fast development run: compress epochs to 1000-2000 and cap "
             "Fourier features, regardless of --mode. NOT for final results.",
    )
    parser.add_argument("--use_siren", action="store_true",
                        help="Force use_siren=True AND activation='sin' (isolate SIREN test)")
    args = parser.parse_args()

    if args.storage is None:
        args.storage = f"sqlite:///logs/{args.problem}/optuna_{args.mode}.db"

    entry = PROBLEM_REGISTRY[args.problem]
    problem_cls    = entry["cls"]
    problem_kwargs = entry["kwargs"]

    # Choose the search space according to mode.
    if args.mode == "baseline":
        space = SearchSpace.baseline()
    elif args.mode == "extended":
        space = SearchSpace()
    else:  # pde_aware
        from feature_router import route_problem
        probe = problem_cls(**problem_kwargs)
        decision = route_problem(probe)
        space = decision.search_space
        logger.info("PDE-aware routing: %s", decision.explain())
    if args.use_siren:
            space.siren_options = [True]
            space.activations = ["sin"]       # SIREN no-op without sin; pin it
            logger.info("Forcing use_siren = True (activation pinned to 'sin')")
    # Fast dev iteration: short epochs for quick smoke/hypothesis checks only.
    # Production (no --dev) uses the full 700-1000 epoch budget, neurons<=200,
    # adamw, LHS sampling, and the two-phase L-BFGS.
    if args.dev:
        space = space.with_epochs(300, 500, step=100)
        space.n_neurons_max = min(space.n_neurons_max, 96)
        logger.info("DEV mode: epochs 300-500, neurons<=96 (fast iteration only; "
                    "use production mode without --dev for real results).")

    cfg = StudyConfig(
        study_name=f"automl_pinn_{args.problem}_{args.mode}",
        n_trials=args.n_trials,
        n_jobs=1,
        storage=args.storage,
        sampler="tpe",
        pruner="median",
    )

    logger.info("Problem: %s (%s) | mode: %s", args.problem, entry["type"], args.mode)

    run_study(
        study_cfg=cfg,
        problem_cls=problem_cls,
        problem_name=args.problem,
        search_space=space,
        problem_kwargs=problem_kwargs,
    )


if __name__ == "__main__":
    main()
