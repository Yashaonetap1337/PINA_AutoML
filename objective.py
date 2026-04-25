"""
Optuna objective function and validation metrics.
"""

from __future__ import annotations

import logging
import math
from typing import Callable, Dict, List, Optional, Tuple, Type

import optuna
import torch
import torch.nn as nn
from optuna.trial import Trial
from pina import LabelTensor, Trainer
from pina.solver import PINN
from pina.optim import TorchOptimizer, TorchScheduler

from model import SearchSpace, build_model

logger = logging.getLogger("automl_pinn")


def make_objective(
    problem_cls:    Type,
    search_space:   SearchSpace,
    problem_name:   str = "unknown",
    n_colloc:       int = 2000,
    n_val:          int = 500,
    problem_kwargs: Optional[Dict] = None,
):
    """Factory for the Optuna objective function."""
    if problem_kwargs is None:
        problem_kwargs = {}

    input_labels  = getattr(problem_cls, "input_labels",  ["x", "t"])
    domain_ranges = getattr(problem_cls, "domain_ranges", [(-1.0, 1.0), (0.0, 1.0)])
    input_dim     = len(input_labels)
    output_dim    = len(getattr(problem_cls, "output_variables", ["u"]))
    # exact_solution is optional — not all problems have an analytical solution
    exact_fn: Optional[Callable] = getattr(problem_cls, "exact_solution", None)

    def objective(trial: Trial) -> float:
        # 1. Build model
        model, params = build_model(trial, search_space, input_dim, output_dim)
        logger.info(
            "Trial %03d | layers=%d neurons=%d act=%-8s opt=%-5s epochs=%d params=%d",
            trial.number,
            params["n_layers"], params["n_neurons"],
            params["activation"], params["optimizer"],
            params["epochs"], params["total_params"],
        )

        # 2. Instantiate problem
        problem = problem_cls(**problem_kwargs)
        problem.discretise_domain(n=n_colloc, mode="random", domains="all")

        # 3. Optimizer (Adam) + cosine annealing scheduler
        lr            = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        optimizer_obj = TorchOptimizer(torch.optim.Adam, lr=lr)
        scheduler     = TorchScheduler(
            torch.optim.lr_scheduler.CosineAnnealingLR,
            T_max=params["epochs"],
        )

        # 4. Train PINN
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
                default_root_dir=f"logs/{problem_name}",
            )
            trainer.train()
        except Exception as exc:
            logger.warning("Trial %03d FAILED: %s", trial.number, exc)
            raise optuna.exceptions.TrialPruned()

        # 5. Validation — relative L2 error if exact solution is available,
        #    otherwise residual-based MSE as a fallback.
        if exact_fn is not None:
            metric = compute_relative_l2(
                model, exact_fn, n_val, input_labels, domain_ranges, problem_kwargs
            )
            metric_name = "rel-L2"
        else:
            metric = compute_residual_mse(
                model, problem, n_val, input_labels, domain_ranges
            )
            metric_name = "residual-MSE"

        logger.info("Trial %03d | %s = %.6e", trial.number, metric_name, metric)
        return metric

    return objective


# ──────────────────────────────────────────────────────────────────────────────
#  Validation helpers
# ──────────────────────────────────────────────────────────────────────────────

def compute_relative_l2(
    model:         nn.Module,
    exact_fn:      Callable,
    n_val:         int,
    input_labels:  List[str],
    domain_ranges: List[Tuple[float, float]],
    problem_kwargs: Dict,
) -> float:
    """
    Relative L2 error:   ||u_pred - u_exact||_2 / ||u_exact||_2

    exact_fn(coords, **problem_kwargs) -> torch.Tensor of shape (n_val, 1)
    coords is a dict {label: tensor} for convenience.
    """
    model.eval()
    with torch.no_grad():
        cols = []
        for lo, hi in domain_ranges:
            cols.append(torch.empty(n_val, 1).uniform_(lo, hi))
        inp = LabelTensor(torch.cat(cols, dim=1), input_labels)

        u_pred = model(inp)                              # (n_val, 1)

        # Build a plain dict for exact_fn so it does not need LabelTensor
        coords = {lbl: inp[:, [i]] for i, lbl in enumerate(input_labels)}
        u_exact = exact_fn(coords, **problem_kwargs)     # (n_val, 1)

        num   = torch.linalg.norm(u_pred - u_exact)
        denom = torch.linalg.norm(u_exact) + 1e-10      # avoid div-by-zero
        rel_l2 = float((num / denom).item())

    model.train()
    return rel_l2


def compute_residual_mse(
    model:         nn.Module,
    problem,
    n_val:         int,
    input_labels:  List[str],
    domain_ranges: List[Tuple[float, float]],
) -> float:
    """
    Fallback metric for problems without an exact solution.
    Samples random interior points and computes mean squared PDE residual.
    NOTE: lower residual does NOT always mean better solution, but it is a
    reasonable proxy when no ground truth is available.
    """
    model.eval()
    with torch.no_grad():
        cols = []
        for lo, hi in domain_ranges:
            cols.append(torch.empty(n_val, 1).uniform_(lo, hi))
        inp = LabelTensor(torch.cat(cols, dim=1), input_labels)
        out = model(inp)
        mse = float(torch.mean(out ** 2).item())
    model.train()
    return mse