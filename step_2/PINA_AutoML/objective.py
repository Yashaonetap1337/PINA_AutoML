"""
Optuna objective function and validation metrics.
"""

from __future__ import annotations

import logging
import math
from typing import Callable, Dict, Optional, Type

import optuna
import torch
from optuna.trial import Trial
from pina import Trainer
from pina.solver import PINN
from pina.optim import TorchOptimizer, TorchScheduler

from model import SearchSpace, build_model
from metrics import relative_l2_error, pde_residual_objective
from reproducibility import seed_everything
from weighting import build_weighting
from callbacks import OptunaPruningCallback
from solvers import build_solver, compatible_solvers

logger = logging.getLogger("automl_pinn")


# Curriculum (Krishnapriyan 2021) — registry of which scalar coefficient to
# anneal per problem. Maps problem_name -> (kwarg_name, anneal_to_target_fn).
# anneal_to_target_fn(target, n_stages) returns the list of coefficient values
# to use across stages, ENDING at `target` (so stage n_stages-1 uses the
# original problem). For problems not in this map, curriculum is a no-op.
def _curriculum_schedule(target: float, n_stages: int):
    """Geometric ramp from a mild value up to target."""
    n = max(1, int(n_stages))
    if n == 1:
        return [target]
    # mild start: target/8, then geometric to target
    start = max(abs(target) / 8.0, 1.0) * (1.0 if target >= 0 else -1.0)
    if abs(start) >= abs(target):
        return [target] * n
    ratio = (target / start) ** (1.0 / (n - 1))
    return [start * (ratio ** i) for i in range(n)]

# Map problem_name -> kwarg name to ramp. Coefficient targets come from the
# problem's original kwargs (we don't hard-code them here, only the kwarg name).
_CURRICULUM_KWARG = {
    "advection":                 "c",
    "advection_hard":            "c",
    "fisher_kpp":                "r",
    "fisher_kpp_hard":           "r",
    "convection_diffusion":      "c",
    "convection_diffusion_hard": "c",
}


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
        # 0. Reproducibility: seed per trial (base + trial number).
        seed_everything(1000 + trial.number)

        # 0b. PDE-aware compatibility filter: narrow solver_types to those
        #     valid for THIS problem (e.g. CausalPINN only for time-dependent).
        #     This is the minimal router role — it removes incompatible
        #     techniques so the search never crashes, without forcing a choice.
        try:
            probe = problem_cls(**problem_kwargs)
            feats = probe.pde_features() if hasattr(probe, "pde_features") else {}
        except Exception:
            feats = {"has_time": "t" in input_labels}
        requested = list(getattr(search_space, "solver_types", ["pinn"]))
        allowed = [s for s in requested if s in compatible_solvers(feats)] or ["pinn"]
        # mutate a shallow copy of the search space for this trial
        import copy as _copy
        ss_trial = _copy.copy(search_space)
        ss_trial.solver_types = allowed

        # 1. Build model (samples solver_type from the compatibility-filtered list)
        model, params = build_model(trial, ss_trial, input_dim, output_dim)
        logger.info(
            "Trial %03d | layers=%d neurons=%d act=%-8s opt=%-5s epochs=%d params=%d",
            trial.number,
            params["n_layers"], params["n_neurons"],
            params["activation"], params["optimizer"],
            params["epochs"], params["total_params"],
        )

        # 2. Instantiate problem and discretise. For the causal solver this
        #    uses a TIME GRID (few ordered time layers x many spatial points)
        #    instead of fully-random points — see solvers.discretise_for_solver.
        problem = problem_cls(**problem_kwargs)
        from solvers import discretise_for_solver
        discretise_for_solver(
            problem,
            solver_type=params.get("solver_type", "pinn"),
            n_colloc=n_colloc,
            colloc_mode=params.get("colloc_mode", "random"),
            n_time_layers=32,
        )

        # 3. Optimizer (Adam / AdamW) + cosine annealing scheduler.
        lr_min = getattr(search_space, "lr_min", 1e-4)
        lr_max = getattr(search_space, "lr_max", 5e-3)
        lr            = trial.suggest_float("lr", lr_min, lr_max, log=True)
        opt_cls = {"adam": torch.optim.Adam,
                   "adamw": torch.optim.AdamW}.get(params["optimizer"],
                                                   torch.optim.Adam)
        optimizer_obj = TorchOptimizer(opt_cls, lr=lr)
        scheduler     = TorchScheduler(
            torch.optim.lr_scheduler.CosineAnnealingLR,
            T_max=params["epochs"],
        )

        # Weight scheme still sampled here; L-BFGS params already sampled in
        # build_model (don't re-sample — avoids Optuna duplicate-param errors).
        weight_scheme = "fixed"
        if getattr(search_space, "weight_schemes", None):
            weight_scheme = trial.suggest_categorical(
                "weight_scheme", search_space.weight_schemes)
        lbfgs_finetune = params.get("lbfgs_finetune", False)
        params["weight_scheme_requested"] = weight_scheme

        # 4. Train PINN. Loss-weighting (fixed/ntk/self_adaptive) is applied via
        #    PINA's weighting= argument.
        weighting_obj, weight_scheme_used = build_weighting(weight_scheme, problem)
        params["weight_scheme"] = weight_scheme_used   # may differ if fallback

        # Split the epoch budget into an Adam phase and (optionally) a real
        # L-BFGS phase — the OLD two-phase logic that reached ~1e-4 on smooth
        # problems. If lbfgs_finetune is False, the whole budget is Adam.
        total_epochs = params["epochs"]
        if lbfgs_finetune:
            cp = params.get("lbfgs_changing_point", 0.7)
            adam_epochs  = max(1, int(total_epochs * cp))
            lbfgs_epochs = max(1, total_epochs - adam_epochs)
            # L-BFGS converges in tens-to-hundreds of steps (Markidis 2021;
            # Rathore 2024). Each "epoch" runs max_iter=20 inner L-BFGS steps,
            # so capping at 100 epochs = up to 2000 steps — plenty for
            # convergence, while avoiding the wasteful 300+ epoch (6000+ step)
            # phases that dominated runtime on heavy trials. Adam keeps the
            # epochs trimmed off the L-BFGS phase, so total work stays similar.
            LBFGS_MAX_EPOCHS = 100
            if lbfgs_epochs > LBFGS_MAX_EPOCHS:
                adam_epochs += lbfgs_epochs - LBFGS_MAX_EPOCHS
                lbfgs_epochs = LBFGS_MAX_EPOCHS
        else:
            adam_epochs, lbfgs_epochs = total_epochs, 0

        # --- Phase 1: Adam, with optional β-curriculum (Krishnapriyan 2021) ---
        # Build the list of curriculum stages. For non-curriculable problems or
        # use_curriculum=False, this is a single-element list = original
        # behavior. For curriculable problems with curriculum enabled, we ramp
        # the dominant coefficient up to its target in `n_stages` steps; the
        # model weights persist across stages (same `model` object), but each
        # stage gets a fresh `problem` and fresh solver.
        use_curr = params.get("use_curriculum", False) and (problem_name in _CURRICULUM_KWARG)
        params["curriculum_active"] = use_curr
        if use_curr:
            kwarg_name = _CURRICULUM_KWARG[problem_name]
            target = float(problem_kwargs.get(kwarg_name))
            n_stages = int(params.get("curriculum_stages", 3))
            schedule = _curriculum_schedule(target, n_stages)
            stage_kwargs_list = []
            for v in schedule:
                stg = dict(problem_kwargs)
                stg[kwarg_name] = v
                stage_kwargs_list.append(stg)
            stage_epochs = max(1, adam_epochs // len(stage_kwargs_list))
            logger.info("Trial %03d | curriculum on %s: %s = %s, %d epochs/stage",
                        trial.number, problem_name, kwarg_name,
                        [f"{v:.3g}" for v in schedule], stage_epochs)
        else:
            stage_kwargs_list = [problem_kwargs]
            stage_epochs = adam_epochs

        # Loop over curriculum stages (1 iteration if no curriculum).
        try:
            for stage_idx, stage_kw in enumerate(stage_kwargs_list):
                if use_curr and stage_idx > 0:
                    # rebuild problem with next coefficient value
                    problem = problem_cls(**stage_kw)
                    from solvers import discretise_for_solver as _disc
                    _disc(problem, solver_type=params.get("solver_type", "pinn"),
                          n_colloc=n_colloc,
                          colloc_mode=params.get("colloc_mode", "random"),
                          n_time_layers=32)
                # build/rebuild solver bound to current problem; model weights
                # persist across stages because `model` object is unchanged.
                pinn, solver_used = build_solver(
                    params.get("solver_type", "pinn"), problem, model,
                    optimizer=optimizer_obj, scheduler=scheduler,
                    weighting=weighting_obj, params=params)
                if stage_idx == 0:
                    params["solver_used"] = solver_used

                pruning_cb = OptunaPruningCallback(trial, report_every=100)
                cb_list = [pruning_cb]
                # Optional RAR / R3 adaptive refinement (Daw 2023). Only on the Adam
                # phase; defensive — if R3Refinement is unavailable or errors, we
                # simply train without it.
                if params.get("use_rar", False) and stage_idx == len(stage_kwargs_list) - 1:
                    # attach RAR only to the FINAL stage (no point refining
                    # points for an interim mild coefficient).
                    try:
                        from pina.callback import R3Refinement
                        cb_list.append(R3Refinement(
                            sample_every=int(params.get("rar_every", 200))))
                        params["rar_used"] = True
                    except Exception as exc:
                        logger.warning("R3Refinement unavailable (%s); training "
                                       "without RAR.", exc)
                        params["rar_used"] = False
                tk = dict(solver=pinn, max_epochs=stage_epochs,
                          enable_progress_bar=False, enable_model_summary=False,
                          default_root_dir=f"logs/{problem_name}",
                          callbacks=cb_list)
                # gradient_clip_val only works with AUTOMATIC optimization. RBA and
                # SelfAdaptivePINN use MANUAL optimization (Lightning raises
                # "Automatic gradient clipping is not supported for manual
                # optimization"). So only add clipping for solvers that use the
                # standard automatic path (pinn, gradient).
                if solver_used in ("pinn", "gradient"):
                    tk["gradient_clip_val"] = 1.0
                try:
                    trainer = Trainer(**tk)
                except TypeError:
                    tk.pop("callbacks", None)
                    trainer = Trainer(**tk)
                    logger.debug("Trainer without callbacks (kwarg unsupported).")
                trainer.train()
        except optuna.exceptions.TrialPruned:
            raise
        except Exception as exc:
            logger.warning("Trial %03d Adam phase FAILED: %s", trial.number, exc)
            raise optuna.exceptions.TrialPruned()

        if getattr(trial, "_pina_pruned", False):
            raise optuna.exceptions.TrialPruned()

        # --- Phase 2: L-BFGS (real, multi-epoch) on the same model ---
        if lbfgs_finetune and lbfgs_epochs > 0:
            lbfgs_lr = params.get("lbfgs_lr", 0.1)
            logger.info("Trial %03d | L-BFGS phase: adam=%d lbfgs=%d lr=%.3f cp=%.2f",
                        trial.number, adam_epochs, lbfgs_epochs, lbfgs_lr,
                        params.get("lbfgs_changing_point", 0.7))
            try:
                lbfgs_opt = TorchOptimizer(torch.optim.LBFGS,
                                           lr=lbfgs_lr, max_iter=20, history_size=50)
                pinn2 = PINN(problem=problem, model=model,
                             optimizer=lbfgs_opt, weighting=weighting_obj)
                Trainer(solver=pinn2, max_epochs=lbfgs_epochs,
                        enable_progress_bar=False, enable_model_summary=False,
                        default_root_dir=f"logs/{problem_name}").train()
            except Exception as exc:
                logger.info("Trial %03d | L-BFGS phase skipped (%s)",
                            trial.number, exc)

        # 5. Validation — relative L2 error if exact solution is available,
        #    otherwise the TRUE physics residual (PDE + IC + BC) as a proxy.
        #    NOTE: we pass the `problem` instance so the residual objective can
        #    call the problem's own equations on held-out points. This replaces
        #    the old mean(u**2) bug that rewarded the trivial u==0 solution.
        val_seed = 7000 + trial.number
        if exact_fn is not None:
            metric = relative_l2_error(
                model, exact_fn, n_val, input_labels, domain_ranges,
                problem_kwargs, seed=val_seed,
            )
            metric_name = "rel-L2"
        else:
            metric = pde_residual_objective(
                model, problem, n_val, input_labels, domain_ranges,
                seed=val_seed,
            )
            metric_name = "residual-phys"

        if not math.isfinite(metric):
            logger.warning("Trial %03d | non-finite metric (%s); pruning.",
                           trial.number, metric_name)
            raise optuna.exceptions.TrialPruned()

        logger.info("Trial %03d | %s = %.6e", trial.number, metric_name, metric)
        return metric

    return objective


def _lbfgs_polish(pinn, problem, max_iter: int = 80, n_points: int = 1000) -> None:
    """
    Polish the already-trained model with a few L-BFGS iterations on the full
    physics loss (PDE + IC + BC), evaluated via the problem's own equations.

    L-BFGS after Adam is a strong quality boost for PINNs (Markidis 2021;
    Rathore et al. ICML 2024 — it reduces the loss-landscape condition number
    by orders of magnitude and often drops the error 1-2 orders). It converges
    in TENS of iterations, so max_iter=80 (not 500) gives almost all the
    benefit at a fraction of the cost. A smaller collocation batch (1000) keeps
    each line-search evaluation cheap.

    Framework-independent: we drive the underlying torch model directly with a
    torch.optim.LBFGS closure, instead of relying on a PINA "switch optimizer"
    API that varies across versions. Uses strong Wolfe line search (required
    for stable L-BFGS in PINNs) and a fixed batch of collocation points.
    """
    from metrics import _sample_from_spec, as_output_labeltensor  # reuse helpers

    model = pinn.model if hasattr(pinn, "model") else pinn
    input_labels = problem.input_labels
    output_variables = getattr(problem, "output_variables", None) or ["u"]
    specs = problem.condition_specs()
    conditions = problem.conditions

    # Pre-sample a fixed batch per condition (L-BFGS needs a stable batch).
    batches = {}
    for name, cond in conditions.items():
        if name not in specs or getattr(cond, "equation", None) is None:
            continue
        pts = _sample_from_spec(specs[name], n_points, input_labels, seed=12345)
        if pts is not None:
            batches[name] = (pts.requires_grad_(True), cond.equation)

    if not batches:
        return

    opt = torch.optim.LBFGS(
        model.parameters(), max_iter=max_iter, line_search_fn="strong_wolfe",
        tolerance_grad=1e-9, tolerance_change=1e-12,
    )

    def closure():
        opt.zero_grad()
        loss = 0.0
        for name, (pts, eq) in batches.items():
            out = model(pts)
            out = as_output_labeltensor(out, pts, output_variables)
            try:
                res = eq.residual(pts, out) if hasattr(eq, "residual") else eq(pts, out)
            except TypeError:
                res = eq.equation(pts, out)
            res_t = res.as_subclass(torch.Tensor) if hasattr(res, "as_subclass") else res
            loss = loss + torch.mean(res_t ** 2)
        loss.backward()
        return loss

    opt.step(closure)

