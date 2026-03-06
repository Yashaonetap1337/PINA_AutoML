"""
AutoML for Physics-Informed Neural Networks (PINN)
===================================================
Интеграция PINA + Optuna для автоматического подбора архитектуры PINN.

Зависимости:
    pip install pina-mathlab optuna torch

Структура файла:
    1. PDEProblem      — определение задачи (PDE + граничные условия)
    2. ModelBuilder    — сборка модели по параметрам Optuna trial
    3. Objective       — обучение + возврат MSE
    4. StudyRunner     — запуск и логирование оптимизации
    5. __main__        — точка входа

Чтобы сменить уравнение: замените класс `BurgersProblem` на свой,
реализовав тот же интерфейс (метод `pde_residual` + условия).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Type

import optuna
import torch
import torch.nn as nn
from optuna.trial import Trial

# ── PINA ──────────────────────────────────────────────────────────────────────
from pina import LabelTensor, Trainer
from pina.solver import PINN
from pina.condition import Condition
from pina.domain import CartesianDomain
from pina.model import FeedForward
from pina.optim import TorchOptimizer, TorchScheduler
from pina.problem import SpatialProblem, TimeDependentProblem
from pina.equation import Equation, FixedValue

# ── Логирование ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("automl_pinn")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  SEARCH SPACE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SearchSpace:
    """Все гиперпараметры, которые перебирает Optuna."""
    n_layers_min: int = 2
    n_layers_max: int = 8
    n_neurons_min: int = 20
    n_neurons_max: int = 128
    activations: List[str] = field(default_factory=lambda: ["tanh", "sin", "softplus"])
    # L-BFGS requires a closure that Lightning does not provide → Adam only
    optimizers: List[str] = field(default_factory=lambda: ["adam"])
    epochs_min: int = 500
    epochs_max: int = 1000


# ══════════════════════════════════════════════════════════════════════════════
# 2.  PDE PROBLEM  ←  ЗАМЕНИТЕ ЭТОТ КЛАСС НА СВОЁ УРАВНЕНИЕ
# ══════════════════════════════════════════════════════════════════════════════

class SinActivation(nn.Module):
    """Синусоидальная активация (не входит в стандартный torch)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


ACTIVATION_MAP: Dict[str, type] = {
    "tanh":     nn.Tanh,
    "sin":      SinActivation,
    "softplus": nn.Softplus,
}


class BurgersProblem(TimeDependentProblem, SpatialProblem):
    """
    Уравнение Бюргерса:
        u_t + u·u_x = ν·u_xx,   x ∈ [-1, 1],  t ∈ [0, 1]

    Начальное условие:  u(x, 0) = -sin(πx)
    Граничные условия:  u(-1, t) = u(1, t) = 0

    Параметр:
        nu (float): кинематическая вязкость, default = 0.01/π
    ──────────────────────────────────────────────────────────────
    КАК АДАПТИРОВАТЬ ПОД ДРУГОЕ УРАВНЕНИЕ:
      1. Измените `spatial_domain`, `temporal_domain`.
      2. Перепишите `pde_residual`, `initial_condition`,
         `boundary_left`, `boundary_right`.
      3. Обновите словарь `conditions` в __init__.
    """

    output_variables = ["u"]
    spatial_domain   = CartesianDomain({"x": [-1.0, 1.0]})
    temporal_domain  = CartesianDomain({"t": [0.0, 1.0]})

    def __init__(self, nu: float = 0.01 / math.pi):
        # Build fresh Condition/domain objects BEFORE super().__init__(),
        # which accesses self.conditions immediately.
        # Equation lambdas take (inp, out) — new PINA API; use self via closure.
        self._conditions = {
            "pde": Condition(
                domain=CartesianDomain({"x": [-1.0, 1.0], "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: self.pde_residual(inp, out)),
            ),
            "ic": Condition(
                domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                equation=Equation(lambda inp, out: self.initial_condition(inp, out)),
            ),
            "bc_left": Condition(
                domain=CartesianDomain({"x": -1.0, "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: self.boundary_left(inp, out)),
            ),
            "bc_right": Condition(
                domain=CartesianDomain({"x": 1.0, "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: self.boundary_right(inp, out)),
            ),
        }
        super().__init__()
        self.nu = nu

    @property
    def conditions(self):
        return self._conditions

    # ── Уравнение в области ────────────────────────────────────────────────────
    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        """Невязка PDE: u_t + u·u_x - ν·u_xx = 0"""
        u    = output_.extract(["u"])
        u_t  = torch.autograd.grad(u.sum(), input_, create_graph=True)[0][:, [1]]
        u_x  = torch.autograd.grad(u.sum(), input_, create_graph=True)[0][:, [0]]
        u_xx = torch.autograd.grad(u_x.sum(), input_, create_graph=True)[0][:, [0]]
        return u_t + u * u_x - self.nu * u_xx

    # ── Начальное условие: u(x,0) = -sin(πx) ──────────────────────────────────
    def initial_condition(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u_pred  = output_.extract(["u"])
        x       = input_.extract(["x"])
        u_exact = -torch.sin(math.pi * x)
        return u_pred - u_exact

    # ── Граничные условия ──────────────────────────────────────────────────────
    def boundary_left(self, _input: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        return output_.extract(["u"])   # u(-1, t) = 0

    def boundary_right(self, _input: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        return output_.extract(["u"])   # u(1, t) = 0


# ══════════════════════════════════════════════════════════════════════════════
# 3.  MODEL BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_model(trial: Trial, search_space: SearchSpace) -> Tuple[FeedForward, Dict]:
    """Собирает модель FeedForward по параметрам Optuna trial."""
    n_layers  = trial.suggest_int("n_layers",  search_space.n_layers_min,
                                               search_space.n_layers_max)
    n_neurons = trial.suggest_int("n_neurons", search_space.n_neurons_min,
                                               search_space.n_neurons_max, step=4)
    activation = trial.suggest_categorical("activation", search_space.activations)
    optimizer  = trial.suggest_categorical("optimizer",  search_space.optimizers)
    epochs     = trial.suggest_int("epochs",   search_space.epochs_min,
                                               search_space.epochs_max, step=100)

    model = FeedForward(
        input_dimensions=2,
        output_dimensions=1,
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


# ══════════════════════════════════════════════════════════════════════════════
# 4.  OBJECTIVE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def make_objective(
    problem_cls:    Type,
    search_space:   SearchSpace,
    n_colloc:       int = 2000,
    n_val:          int = 500,
    problem_kwargs: Optional[Dict] = None,
):
    """Фабрика objective-функции для Optuna."""
    if problem_kwargs is None:
        problem_kwargs = {}

    def objective(trial: Trial) -> float:
        # ── 1. Сборка модели ───────────────────────────────────────────────
        model, params = build_model(trial, search_space)
        logger.info(
            "Trial %03d | layers=%d neurons=%d act=%-8s opt=%-5s epochs=%d params=%d",
            trial.number,
            params["n_layers"], params["n_neurons"],
            params["activation"], params["optimizer"],
            params["epochs"], params["total_params"],
        )

        # ── 2. Инициализация задачи ────────────────────────────────────────
        problem = problem_cls(**problem_kwargs)
        problem.discretise_domain(n=n_colloc, mode="random", domains="all")

        # ── 3. Оптимизатор Adam + косинусный планировщик ──────────────────
        lr            = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        optimizer_obj = TorchOptimizer(torch.optim.Adam, lr=lr)
        scheduler     = TorchScheduler(
            torch.optim.lr_scheduler.CosineAnnealingLR,
            T_max=params["epochs"],
        )

        # ── 4. Создание и обучение PINN ────────────────────────────────────
        pinn = PINN(
            problem=problem,
            model=model,
            optimizer=optimizer_obj,
            scheduler=scheduler,
        )

        try:
            trainer = Trainer(
                solver=pinn,
                max_epochs=params["epochs"],
                enable_progress_bar=False,
                enable_model_summary=False,
                gradient_clip_val=1.0,
            )
            trainer.train()
        except Exception as exc:
            logger.warning("Trial %03d FAILED: %s", trial.number, exc)
            raise optuna.exceptions.TrialPruned()

        # ── 5. Валидация: MSE на случайных точках ─────────────────────────
        mse = _compute_validation_mse(model, n_val)
        logger.info("Trial %03d | MSE = %.6e  ✓", trial.number, mse)
        return mse

    return objective


def _compute_validation_mse(model: nn.Module, n_val: int) -> float:
    """Считает MSE невязки PDE на `n_val` случайных точках."""
    model.eval()
    with torch.no_grad():
        x_val = torch.empty(n_val, 1).uniform_(-1.0, 1.0)
        t_val = torch.empty(n_val, 1).uniform_(0.0, 1.0)
        inp   = LabelTensor(torch.cat([x_val, t_val], dim=1), ["x", "t"])
        out   = model(inp)
        mse   = float(torch.mean(out ** 2).item())
    model.train()
    return mse


# ══════════════════════════════════════════════════════════════════════════════
# 5.  STUDY RUNNER
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class StudyConfig:
    """Конфигурация Optuna Study."""
    study_name: str          = "automl_pinn_burgers"
    n_trials:   int          = 30
    n_jobs:     int          = 1
    storage:    Optional[str] = None
    sampler:    str          = "tpe"
    pruner:     str          = "median"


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


def run_study(
    study_cfg:      StudyConfig,
    problem_cls:    Type        = BurgersProblem,
    search_space:   SearchSpace = None,
    problem_kwargs: Dict        = None,
) -> optuna.Study:
    """Создаёт и запускает Optuna Study."""
    if search_space is None:
        search_space = SearchSpace()
    if problem_kwargs is None:
        problem_kwargs = {}

    objective = make_objective(
        problem_cls=problem_cls,
        search_space=search_space,
        problem_kwargs=problem_kwargs,
    )

    study = optuna.create_study(
        study_name=study_cfg.study_name,
        direction="minimize",
        sampler=build_sampler(study_cfg.sampler),
        pruner=build_pruner(study_cfg.pruner),
        storage=study_cfg.storage,
        load_if_exists=True,
    )

    study.optimize(
        objective,
        n_trials=study_cfg.n_trials,
        n_jobs=study_cfg.n_jobs,
        callbacks=[_log_trial_callback],
        show_progress_bar=False,
    )

    _print_results(study)
    return study


def _log_trial_callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
    if trial.state == optuna.trial.TrialState.COMPLETE:
        logger.info(
            "─── Trial %03d completed │ value=%.6e │ best=%.6e",
            trial.number, trial.value, study.best_value,
        )


def _print_results(study: optuna.Study) -> None:
    best = study.best_trial
    print("\n" + "═" * 60)
    print(f"  РЕЗУЛЬТАТЫ ОПТИМИЗАЦИИ: {study.study_name}")
    print("═" * 60)
    print(f"  Лучший trial : #{best.number}")
    print(f"  Лучший MSE   : {best.value:.6e}")
    print("  Параметры    :")
    for k, v in best.params.items():
        print(f"    {k:<15} = {v}")
    print("═" * 60 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# 6.  ТОЧКА ВХОДА
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    space = SearchSpace(
        n_layers_min=2,   n_layers_max=6,
        n_neurons_min=32, n_neurons_max=128,
        activations=["tanh", "sin", "softplus"],
        optimizers=["adam"],
        epochs_min=500,   epochs_max=1000,
    )

    cfg = StudyConfig(
        study_name="automl_pinn_burgers",
        n_trials=30,
        n_jobs=1,
        storage="sqlite:///automl_pinn.db",
        sampler="tpe",
        pruner="median",
    )

    study = run_study(
        study_cfg=cfg,
        problem_cls=BurgersProblem,
        search_space=space,
        problem_kwargs={"nu": 0.01 / math.pi},
    )

    import json
    with open("best_params.json", "w") as f:
        json.dump(study.best_params, f, indent=2)
    logger.info("Лучшие параметры сохранены в best_params.json")
