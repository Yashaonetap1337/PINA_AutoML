"""
run_experiments.py  —  batch AutoML sweeps across problems
===========================================================

Runs an Optuna study per problem (each in its own SQLite-backed study so they
can be inspected/resumed independently), in a chosen search-space mode. This is
the data-collection step for the hypothesis "PDE feature -> best hyperparameters":
after running, analyze_studies.py extracts which hyperparameters the top trials
prefer per problem.

Examples
--------
# Quick dev sweep over ALL problems (1000-2000 epochs), 30 trials each:
python run_experiments.py --mode extended --dev --n_trials 30

# Production sweep over all problems, 100 trials, on the cluster:
python run_experiments.py --mode extended --n_trials 100

# Subset:
python run_experiments.py --problems helmholtz allen_cahn poisson --dev

Each study is saved to:  logs/<problem>/study_<mode>[_dev].db
Study name:              automl_<problem>_<mode>

Use --n_jobs to parallelise trials within a problem (one GPU, enough memory),
or run multiple problems on separate cluster jobs pointing at the same db.
"""

from __future__ import annotations

import argparse
import logging
import time

from problems import PROBLEM_REGISTRY
from model import SearchSpace
from study import StudyConfig, run_study

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("automl_pinn")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    pass


def make_space(mode: str, dev: bool, problem_cls=None, problem_kwargs=None) -> SearchSpace:
    if mode == "baseline":
        space = SearchSpace.baseline()
    elif mode == "extended":
        space = SearchSpace.extended()
    elif mode == "pde_aware":
        from feature_router import route_problem
        decision = route_problem(problem_cls(**(problem_kwargs or {})))
        space = decision.search_space
        logger.info("  routing: %s", decision.explain())
    else:
        raise ValueError(mode)

    if dev:
        space = space.with_epochs(300, 500, step=100)
        space.n_neurons_max = min(space.n_neurons_max, 96)
    return space


def main() -> None:
    available = list(PROBLEM_REGISTRY.keys())
    ap = argparse.ArgumentParser(description="Batch AutoML PINN sweeps")
    ap.add_argument("--problems", nargs="+", default=available,
                    choices=available,
                    help="Subset of problems (default: all).")
    ap.add_argument("--mode", default="extended",
                    choices=["baseline", "extended", "pde_aware"])
    ap.add_argument("--n_trials", type=int, default=30)
    ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--dev", action="store_true",
                    help="Fast dev run (1000-2000 epochs).")
    ap.add_argument("--sampler", default="tpe", choices=["tpe", "random"])
    ap.add_argument("--pruner", default="median", choices=["median", "hyperband", "none"])
    args = ap.parse_args()

    suffix = f"{args.mode}{'_dev' if args.dev else ''}"
    logger.info("Batch sweep | problems=%s | mode=%s | dev=%s | trials=%d",
                args.problems, args.mode, args.dev, args.n_trials)

    summary = []
    for name in args.problems:
        entry = PROBLEM_REGISTRY[name]
        cls, kwargs, ptype = entry["cls"], entry["kwargs"], entry["type"]
        logger.info("=" * 70)
        logger.info("PROBLEM: %s (%s)", name, ptype)

        space = make_space(args.mode, args.dev, cls, kwargs)
        storage = f"sqlite:///logs/{name}/study_{suffix}.db"
        cfg = StudyConfig(
            study_name=f"automl_{name}_{suffix}",
            n_trials=args.n_trials,
            n_jobs=args.n_jobs,
            storage=storage,
            sampler=args.sampler,
            pruner=args.pruner,
        )

        t0 = time.time()
        try:
            study = run_study(
                study_cfg=cfg,
                problem_cls=cls,
                problem_name=name,
                search_space=space,
                problem_kwargs=kwargs,
            )
            best = study.best_value if study and study.best_trial else float("nan")
            dt = time.time() - t0
            summary.append((name, ptype, best, dt, storage))
            logger.info("DONE %s | best=%.3e | %.0fs", name, best, dt)
        except Exception as exc:
            logger.error("FAILED %s: %s", name, exc)
            summary.append((name, ptype, float("nan"), time.time() - t0, storage))

    # Final summary table
    logger.info("=" * 70)
    logger.info("SWEEP SUMMARY (%s)", suffix)
    logger.info("%-14s %-11s %-12s %-8s", "problem", "type", "best_metric", "time_s")
    for name, ptype, best, dt, _ in summary:
        logger.info("%-14s %-11s %-12.3e %-8.0f", name, ptype, best, dt)
    logger.info("Studies saved under logs/<problem>/study_%s.db", suffix)
    logger.info("Next: python analyze_studies.py --mode %s%s",
                args.mode, " --dev" if args.dev else "")


if __name__ == "__main__":
    main()
