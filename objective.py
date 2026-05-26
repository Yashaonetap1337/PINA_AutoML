"""
Optuna objective function and validation metrics — v2
=====================================================
Changes from v1:
  - Passes colloc_mode to discretise_domain (random / lhs).
  - Supports AdamW optimizer.
  - Passes is_time_dependent and problem_name to build_model.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional, Tuple, Type

import optuna
import torch
import torch.nn as nn
from optuna.trial import Trial
from pina import LabelTensor, Trainer
from pina.solver import PINN
from pina.optim import TorchOptimizer, TorchScheduler

from model import SearchSpace, build_model
from reference_solutions import load_reference, interpolate_reference

logger = logging.getLogger("automl_pinn")

# Загружаем численные эталоны один раз при импорте модуля.
# Если файлы не найдены — предупреждение, fallback на residual MSE.
_NUMERICAL_REFS = {}
for _prob, _path in [("allen_cahn", "refs/allen_cahn_reference.pt"),
                     ("burgers",    "refs/burgers_reference.pt")]:
    try:
        _NUMERICAL_REFS[_prob] = load_reference(_path)
        logger.info("Numerical reference loaded: %s", _path)
    except FileNotFoundError:
        logger.warning(
            "Reference not found for '%s' (%s). "
            "Run reference_solutions.py first. Falling back to residual MSE.",
            _prob, _path
        )




def make_objective(
    problem_cls:    Type,
    search_space:   SearchSpace,
    problem_name:   str = "unknown",
    n_colloc:       int = 2000,
    n_val:          int = 500,
    problem_kwargs: Optional[Dict] = None,
):
    if problem_kwargs is None:
        problem_kwargs = {}

    input_labels  = getattr(problem_cls, "input_labels",  ["x", "t"])
    domain_ranges = getattr(problem_cls, "domain_ranges", [(-1.0, 1.0), (0.0, 1.0)])
    input_dim     = len(input_labels)
    output_dim    = len(getattr(problem_cls, "output_variables", ["u"]))
    exact_fn: Optional[Callable] = getattr(problem_cls, "exact_solution", None)
    is_time_dependent = "t" in input_labels

    def objective(trial: Trial) -> float:
        model, params = build_model(
            trial, search_space, input_dim, output_dim,
            is_time_dependent=is_time_dependent,
            problem_name=problem_name,
        )
        logger.info(
            "Trial %03d | layers=%d neurons=%d act=%-8s opt=%-5s epochs=%d "
            "colloc=%-6s fourier=%s causal=%.2f params=%d",
            trial.number,
            params["n_layers"], params["n_neurons"], params["activation"],
            params["optimizer"], params["epochs"], params["colloc_mode"],
            params["use_fourier"], params["causal_eps"], params["total_params"],
        )

        problem = problem_cls(**problem_kwargs)
        problem.discretise_domain(
            n=n_colloc, mode=params["colloc_mode"], domains="all"
        )

        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        opt_cls = {
            "adam":  torch.optim.Adam,
            "adamw": torch.optim.AdamW,
        }[params["optimizer"]]
        optimizer_obj = TorchOptimizer(opt_cls, lr=lr)
        scheduler = TorchScheduler(
            torch.optim.lr_scheduler.CosineAnnealingLR,
            T_max=params["epochs"],
        )

        if params["use_lbfgs"]:
            # Фаза 1: Adam
            adam_epochs  = max(1, int(params["epochs"] * params["changing_point"]))
            lbfgs_epochs = max(1, params["epochs"] - adam_epochs)
            pinn = PINN(problem=problem, model=model,
                        optimizer=optimizer_obj, scheduler=scheduler)
            try:
                Trainer(solver=pinn, max_epochs=adam_epochs,
                        enable_progress_bar=False, enable_model_summary=False,
                        enable_checkpointing=False, gradient_clip_val=1.0,
                        default_root_dir=f"logs/{problem_name}",
                        logger=False).train()
            except Exception as exc:
                logger.warning("Trial %03d Adam phase FAILED: %s", trial.number, exc)
                raise optuna.exceptions.TrialPruned()
            # Фаза 2: L-BFGS на той же модели
            logger.info(
                "Trial %03d | L-BFGS phase: adam_epochs=%d lbfgs_epochs=%d "
                "lbfgs_lr=%.3f changing_point=%.2f",
                trial.number, adam_epochs, lbfgs_epochs,
                params["lbfgs_lr"], params["changing_point"],
            )
            lbfgs_opt = TorchOptimizer(torch.optim.LBFGS,
                                       lr=params["lbfgs_lr"],
                                       max_iter=20,
                                       history_size=50)
            pinn2 = PINN(problem=problem, model=model, optimizer=lbfgs_opt)
            try:
                Trainer(solver=pinn2, max_epochs=lbfgs_epochs,
                        enable_progress_bar=False, enable_model_summary=False,
                        enable_checkpointing=False,
                        default_root_dir=f"logs/{problem_name}",
                        logger=False).train()
            except Exception as exc:
                logger.warning("Trial %03d L-BFGS phase FAILED: %s", trial.number, exc)
                raise optuna.exceptions.TrialPruned()
        else:
            pinn = PINN(problem=problem, model=model,
                        optimizer=optimizer_obj, scheduler=scheduler)
            try:
                Trainer(solver=pinn, max_epochs=params["epochs"],
                        enable_progress_bar=False, enable_model_summary=False,
                        enable_checkpointing=False, gradient_clip_val=1.0,
                        default_root_dir=f"logs/{problem_name}",
                        logger=False).train()
            except Exception as exc:
                logger.warning("Trial %03d FAILED: %s", trial.number, exc)
                raise optuna.exceptions.TrialPruned()

        if exact_fn is not None:
            # Задачи с замкнутым аналитическим решением
            metric = compute_relative_l2(
                model, exact_fn, n_val, input_labels, domain_ranges, problem_kwargs
            )
            metric_name = "rel-L2 (exact)"
        elif problem_name in _NUMERICAL_REFS:
            # Задачи без аналитического решения, но с численным эталоном
            ref  = _NUMERICAL_REFS[problem_name]
            cols = [torch.empty(n_val, 1).uniform_(lo, hi)
                    for lo, hi in domain_ranges]
            x_q  = cols[0]   # x-координаты запроса
            t_q  = cols[1]   # t-координаты запроса
            inp  = LabelTensor(torch.cat(cols, dim=1), input_labels)
            model.eval()
            with torch.no_grad():
                u_pred  = model(inp)
                u_ref   = interpolate_reference(ref, x_q, t_q)
                num     = torch.linalg.norm(u_pred - u_ref)
                denom   = torch.linalg.norm(u_ref) + 1e-10
                metric  = float((num / denom).item())
            model.train()
            metric_name = "rel-L2 (numerical)"
        else:
            # Fallback: residual MSE (ненадёжная метрика, только если нет эталона)
            metric = compute_residual_mse(
                model, problem, n_val, input_labels, domain_ranges
            )
            metric_name = "residual-MSE (no reference)"

        logger.info("Trial %03d | %s = %.6e", trial.number, metric_name, metric)
        return metric

    return objective


def compute_relative_l2(
    model:          nn.Module,
    exact_fn:       Callable,
    n_val:          int,
    input_labels:   List[str],
    domain_ranges:  List[Tuple[float, float]],
    problem_kwargs: Dict,
) -> float:
    model.eval()
    with torch.no_grad():
        cols    = [torch.empty(n_val, 1).uniform_(lo, hi) for lo, hi in domain_ranges]
        inp     = LabelTensor(torch.cat(cols, dim=1), input_labels)
        u_pred  = model(inp)
        coords  = {lbl: inp[:, [i]] for i, lbl in enumerate(input_labels)}
        u_exact = exact_fn(coords, **problem_kwargs)
        num     = torch.linalg.norm(u_pred - u_exact)
        denom   = torch.linalg.norm(u_exact) + 1e-10
    model.train()
    return float((num / denom).item())


def compute_residual_mse(
    model:         nn.Module,
    problem,
    n_val:         int,
    input_labels:  List[str],
    domain_ranges: List[Tuple[float, float]],
) -> float:
    model.eval()
    with torch.no_grad():
        cols = [torch.empty(n_val, 1).uniform_(lo, hi) for lo, hi in domain_ranges]
        inp  = LabelTensor(torch.cat(cols, dim=1), input_labels)
        out  = model(inp)
        mse  = float(torch.mean(out ** 2).item())
    model.train()
    return mse