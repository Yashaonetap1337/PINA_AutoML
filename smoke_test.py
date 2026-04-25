"""
smoke_test.py  —  быстрая проверка перед запуском на кластере
==============================================================
Запускается на CPU — цель только убедиться что код не падает с ошибкой,
а не проверить качество решения.

Usage:
    python smoke_test.py                               # все задачи
    python smoke_test.py --problems burgers wave       # конкретные задачи
    python smoke_test.py --fast                        # по одному из каждого типа
"""

from __future__ import annotations

import os
# Принудительно CPU + отключаем distributed.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _var in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "NODE_RANK",
             "SLURM_NTASKS", "SLURM_PROCID", "SLURM_LOCALID",
             "SLURM_NODEID", "TORCHELASTIC_RESTART_COUNT",
             "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE"):
    os.environ.pop(_var, None)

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
logging.basicConfig(level=logging.WARNING,
                    format="%(asctime)s | %(levelname)-8s | %(message)s")

SMOKE_SPACE = SearchSpace(
    n_layers_min=2,   n_layers_max=2,
    n_neurons_min=16, n_neurons_max=16,
    activations=["tanh"],
    optimizers=["adam"],
    epochs_min=50,    epochs_max=50,
    collocation_modes=["random", "lh"],
    search_fourier=False,
    search_causal=False,
)

FAST_PROBLEMS = ["poisson", "heat", "wave"]


def run_smoke(problem_name: str) -> tuple[bool, float, str]:
    entry = PROBLEM_REGISTRY[problem_name]
    cfg = StudyConfig(
        study_name=f"smoke_{problem_name}",
        n_trials=2,
        n_jobs=1,
        storage=None,   # in-memory, не трогает файлы на диске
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
    parser = argparse.ArgumentParser(description="Smoke test (CPU only)")
    parser.add_argument("--problems", nargs="+", choices=available, default=None)
    parser.add_argument("--fast", action="store_true",
                        help="One problem per PDE type")
    args = parser.parse_args()

    problems = (FAST_PROBLEMS if args.fast
                else args.problems if args.problems
                else available)

    print(f"\nSmoke test [{len(problems)} problem(s), CPU, 2 trials × 50 epochs]")
    print("-" * 55)

    results = {}
    for name in problems:
        pde_type = PROBLEM_REGISTRY[name]["type"]
        print(f"  {name:<12} ({pde_type:<12}) ... ", end="", flush=True)
        ok, elapsed, err = run_smoke(name)
        print(f"{'OK' if ok else 'FAILED'}  ({elapsed:.1f}s)")
        if not ok:
            last = [l for l in err.strip().splitlines() if l.strip()][-1]
            print(f"    └─ {last}")
        results[name] = ok

    print("-" * 55)
    n_ok = sum(results.values())
    n_fail = len(results) - n_ok

    if n_fail == 0:
        print(f"  All {n_ok} passed. Safe to submit to cluster.\n")
        sys.exit(0)
    else:
        print(f"  {n_ok} passed, {n_fail} FAILED: "
              f"{[p for p,ok in results.items() if not ok]}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()