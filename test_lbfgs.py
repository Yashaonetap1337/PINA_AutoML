"""
test_lbfgs.py — быстрая проверка что L-BFGS вызывается.
Использует optuna.trial.FixedTrial: параметры фиксированы,
Optuna не нужен. Запускается ~1-2 минуты на CPU.

Usage:
    python test_lbfgs.py                  # тест на heat (быстрее всего)
    python test_lbfgs.py --problem wave
"""

import os
for _var in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "NODE_RANK",
             "SLURM_NTASKS", "SLURM_PROCID", "SLURM_LOCALID",
             "SLURM_NODEID", "TORCHELASTIC_RESTART_COUNT",
             "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE"):
    os.environ.pop(_var, None)

import argparse
import logging

import optuna
from optuna.trial import FixedTrial

from model import SearchSpace, build_model
from objective import make_objective
from problems import PROBLEM_REGISTRY

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-8s | %(message)s")

# Фиксированные параметры — гарантируем use_lbfgs="yes"
FIXED_PARAMS = {
    "n_layers":       2,
    "n_neurons":      32,
    "activation":     "tanh",
    "optimizer":      "adam",
    "epochs":         100,       # мало — только чтобы проверить вызов
    "colloc_mode":    "random",
    "use_fourier":    "no",
    "lr":             1e-3,
    # L-BFGS
    "use_lbfgs":      "yes",
    "changing_point": 0.7,       # 70 эпох Adam, 30 эпох L-BFGS
    "lbfgs_lr":       0.1,
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", default="heat",
                        choices=list(PROBLEM_REGISTRY.keys()))
    args = parser.parse_args()

    entry = PROBLEM_REGISTRY[args.problem]

    # causal_eps нужен только для time-dependent задач с search_causal=True
    params = dict(FIXED_PARAMS)
    if "t" in getattr(entry["cls"], "input_labels", []):
        params["causal_eps"] = 0.0

    print(f"\nТестируем L-BFGS на задаче: {args.problem}")
    print(f"Параметры: {params}\n")

    trial = FixedTrial(params)

    space = SearchSpace(
        n_layers_min=2, n_layers_max=2,
        n_neurons_min=32, n_neurons_max=32,
        activations=["tanh"],
        optimizers=["adam"],
        epochs_min=100, epochs_max=100,
        collocation_modes=["random"],
        search_fourier=False,
        search_causal=False,
        search_lbfgs=True,
    )

    objective = make_objective(
        problem_cls=entry["cls"],
        search_space=space,
        problem_name=args.problem,
        n_colloc=200,
        n_val=100,
        problem_kwargs=entry["kwargs"],
    )

    value = objective(trial)
    print(f"\nРезультат: {value:.6e}")
    print("Если выше было 'L-BFGS phase:' — оптимизатор работает.")

if __name__ == "__main__":
    main()