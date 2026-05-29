"""
smoke_test.py  —  быстрая проверка перед запуском на кластере
==============================================================
Прогоняет каждую задачу с минимальными параметрами (2 триала, 100 эпох,
маленькая сеть) чтобы убедиться что код не падает.

Время: ~1–3 мин на CPU, ~30 сек на GPU.

Usage:
    python smoke_test.py              # все задачи
    python smoke_test.py --problems burgers wave poisson
    python smoke_test.py --fast       # только по одному представителю каждого типа
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback

import optuna

from model import SearchSpace
from problems import PROBLEM_REGISTRY
from study import StudyConfig, run_study

optuna.logging.set_verbosity(optuna.logging.ERROR)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)

# Одна маленькая архитектура — фиксируем, чтобы не тратить время на поиск
SMOKE_SPACE = SearchSpace(
    n_layers_min=2,   n_layers_max=2,
    n_neurons_min=16, n_neurons_max=16,
    activations=["tanh"],
    optimizers=["adam"],
    epochs_min=100,   epochs_max=100,
)

SMOKE_CFG = StudyConfig(
    n_trials=2,
    n_jobs=1,
    storage=None,      # in-memory, не пишет на диск
    sampler="tpe",
    pruner="median",
)

# One representative per type for --fast mode. Includes burgers because it is
# the main problem that exercises the residual (no-exact-solution) objective —
# the part most likely to break after the Step 1 metric rewrite.
FAST_PROBLEMS = ["poisson", "heat", "burgers", "wave"]


def run_smoke(problem_name: str) -> tuple[bool, float, str]:
    """
    Returns (ok: bool, elapsed_sec: float, error_msg: str)
    """
    entry = PROBLEM_REGISTRY[problem_name]
    cfg = StudyConfig(
        study_name=f"smoke_{problem_name}",
        n_trials=2,
        n_jobs=1,
        storage=None,
        sampler="tpe",
        pruner="median",
    )
    t0 = time.time()
    try:
        run_study(
            study_cfg=cfg,
            problem_cls=entry["cls"],
            problem_name=problem_name,
            search_space=SMOKE_SPACE,
            problem_kwargs=entry["kwargs"],
        )
        return True, time.time() - t0, ""
    except Exception:
        return False, time.time() - t0, traceback.format_exc()


def main() -> None:
    available = list(PROBLEM_REGISTRY.keys())
    parser = argparse.ArgumentParser(description="Smoke test before cluster run")
    parser.add_argument("--problems", nargs="+", choices=available,
                        default=None, help="Subset of problems to test")
    parser.add_argument("--fast", action="store_true",
                        help="Test only one problem per PDE type")
    args = parser.parse_args()

    if args.fast:
        problems = FAST_PROBLEMS
    elif args.problems:
        problems = args.problems
    else:
        problems = available

    print(f"\nSmoke test: {len(problems)} problem(s) × 2 trials × 100 epochs")
    print("-" * 55)

    results = {}
    for problem in problems:
        pde_type = PROBLEM_REGISTRY[problem]["type"]
        print(f"  {problem:<12} ({pde_type:<12}) ... ", end="", flush=True)
        ok, elapsed, err = run_smoke(problem)
        status = "OK" if ok else "FAILED"
        print(f"{status}  ({elapsed:.1f}s)")
        if not ok:
            # показываем только последнюю строку трейсбека — достаточно для диагностики
            last_line = [l for l in err.strip().splitlines() if l.strip()][-1]
            print(f"    └─ {last_line}")
        results[problem] = ok

    print("-" * 55)
    n_ok     = sum(results.values())
    n_failed = len(results) - n_ok

    if n_failed == 0:
        print(f"  All {n_ok} problems passed. Safe to submit to cluster.")
        sys.exit(0)
    else:
        print(f"  {n_ok} passed, {n_failed} FAILED:")
        for p, ok in results.items():
            if not ok:
                print(f"    - {p}")
        print("\n  Fix the errors above before running on the cluster.")
        sys.exit(1)


if __name__ == "__main__":
    main()