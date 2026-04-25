"""
Optuna Study configuration, construction, and execution.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, Optional, Type

import optuna

from model import SearchSpace
from objective import make_objective

logger = logging.getLogger("automl_pinn")


@dataclass
class StudyConfig:
    """Optuna Study configuration."""
    study_name: str           = "automl_pinn"
    n_trials:   int           = 30
    n_jobs:     int           = 1
    storage:    Optional[str] = None
    sampler:    str           = "tpe"
    pruner:     str           = "median"


def build_sampler(name: str):
    if name == "tpe":
        return optuna.samplers.TPESampler(seed=42)
    elif name == "cmaes":
        return optuna.samplers.CmaEsSampler(seed=42)
    return optuna.samplers.RandomSampler(seed=42)


def build_pruner(name: str):
    if name == "median":
        return optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=100)
    elif name == "hyperband":
        return optuna.pruners.HyperbandPruner()
    return optuna.pruners.NopPruner()


def _create_study(study_cfg: StudyConfig) -> optuna.Study:
    """
    Создаёт или загружает Optuna Study.

    Если существующая база несовместима с текущим пространством поиска
    (например, после обновления кода добавились новые параметры),
    удаляем старый .db файл и создаём study заново.
    Это лучше чем падать с ValueError на каждом триале.
    """
    kwargs = dict(
        study_name=study_cfg.study_name,
        direction="minimize",
        sampler=build_sampler(study_cfg.sampler),
        pruner=build_pruner(study_cfg.pruner),
        storage=study_cfg.storage,
        load_if_exists=True,
    )
    try:
        return optuna.create_study(**kwargs)
    except Exception as e:
        # Если storage — SQLite файл, пробуем пересоздать
        if study_cfg.storage and study_cfg.storage.startswith("sqlite:///"):
            db_path = study_cfg.storage.replace("sqlite:///", "")
            if os.path.exists(db_path):
                logger.warning(
                    "Study '%s' несовместима с текущим кодом (%s). "
                    "Удаляю %s и создаю заново.",
                    study_cfg.study_name, e, db_path,
                )
                os.remove(db_path)
                return optuna.create_study(**kwargs)
        raise


def run_study(
    study_cfg:      StudyConfig,
    problem_cls:    Type,
    problem_name:   str = "unknown",
    search_space:   SearchSpace = None,
    problem_kwargs: Optional[Dict] = None,
) -> optuna.Study:
    """Create and run an Optuna Study."""
    if search_space is None:
        search_space = SearchSpace()
    if problem_kwargs is None:
        problem_kwargs = {}

    os.makedirs(os.path.join("logs", problem_name), exist_ok=True)

    objective = make_objective(
        problem_cls=problem_cls,
        search_space=search_space,
        problem_name=problem_name,
        problem_kwargs=problem_kwargs,
    )

    study = _create_study(study_cfg)

    study.optimize(
        objective,
        n_trials=study_cfg.n_trials,
        n_jobs=study_cfg.n_jobs,
        callbacks=[_log_trial_callback],
        show_progress_bar=False,
    )

    _print_results(study)
    _save_results(study, problem_name)
    return study


def _log_trial_callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
    if trial.state == optuna.trial.TrialState.COMPLETE:
        logger.info(
            "Trial %03d completed | value=%.6e | best=%.6e",
            trial.number, trial.value, study.best_value,
        )


def _print_results(study: optuna.Study) -> None:
    best = study.best_trial
    print("\n" + "=" * 60)
    print(f"  RESULTS: {study.study_name}")
    print("=" * 60)
    print(f"  Best trial  : #{best.number}")
    print(f"  Best value  : {best.value:.6e}")
    print("  Parameters  :")
    for k, v in best.params.items():
        print(f"    {k:<15} = {v}")
    print("=" * 60 + "\n")


def _save_results(study: optuna.Study, problem_name: str) -> None:
    """Save best_params.json and top10_params.json into logs/<problem>/."""
    out_dir = os.path.join("logs", problem_name)
    os.makedirs(out_dir, exist_ok=True)

    best = study.best_trial
    best_path = os.path.join(out_dir, "best_params.json")
    with open(best_path, "w") as f:
        json.dump(
            {"trial": best.number, "value": best.value, "params": best.params},
            f, indent=2,
        )
    logger.info("Best parameters saved to %s", best_path)

    completed = [t for t in study.trials
                 if t.state == optuna.trial.TrialState.COMPLETE]
    top10 = sorted(completed, key=lambda t: t.value)[:10]
    top10_data = [
        {"rank": i + 1, "trial": t.number, "value": t.value, "params": t.params}
        for i, t in enumerate(top10)
    ]
    top10_path = os.path.join(out_dir, "top10_params.json")
    with open(top10_path, "w") as f:
        json.dump(top10_data, f, indent=2)
    logger.info("Top-10 parameters saved to %s", top10_path)