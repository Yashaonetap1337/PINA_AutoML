"""
Validation metrics for AutoML PINN  (Step 1 / M1 — fixed version)
=================================================================

WHY THIS FILE EXISTS
--------------------
The previous metric in objective.py had a critical bug that made the AutoML
search optimise the WRONG objective:

    def compute_residual_mse(model, problem, ...):
        out = model(inp)
        mse = torch.mean(out ** 2)      # <-- mean of u^2, NOT the PDE residual
        return mse

`mean(u**2)` is just the average squared *output* of the network. A network
that predicts the trivial solution u(x,t) ≡ 0 scores a PERFECT 0.0 on this
metric. For problems without an analytical solution (Burgers, Allen-Cahn) the
search was therefore rewarding the collapse-to-zero failure mode that
Krishnapriyan et al. (2021) describe. Every conclusion drawn from those
sweeps would be invalid.

This module replaces it with two correct objectives:

  1. relative_l2_error(...)   — when an analytical/reference solution exists.
                                Properly samples the (space[, time]) domain and
                                compares prediction vs exact in the relative L2
                                norm:  ||u_pred - u_exact|| / ||u_exact||.

  2. pde_residual_objective(...) — proxy when no exact solution exists. It
                                evaluates the ACTUAL PDE residual + IC/BC
                                residuals via the problem's own equations, so a
                                u≡0 network is correctly penalised by the
                                interior PDE term and the (generally non-zero)
                                initial condition term.

Both rely on the problem object exposing its sampling domains and conditions,
which the PINA problems in problems.py already do. The helper
`build_validation_points(...)` centralises domain sampling so the two metrics
sample points the same way.

A note on the proxy objective: Auto-PINN (Wang et al., 2022) showed that
training loss correlates well with test error and is usable as a proxy. The
key word is *training loss* = the full physics loss (PDE + IC + BC), NOT the
bare output magnitude. pde_residual_objective reconstructs exactly that
physics loss for held-out validation points.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from pina import LabelTensor

logger = logging.getLogger("automl_pinn")


# ──────────────────────────────────────────────────────────────────────────────
#  Domain sampling
# ──────────────────────────────────────────────────────────────────────────────

def build_validation_points(
    n_val: int,
    input_labels: List[str],
    domain_ranges: List[Tuple[float, float]],
    seed: Optional[int] = None,
    requires_grad: bool = False,
) -> LabelTensor:
    """
    Uniformly sample `n_val` interior points of the (space[, time]) box and
    return them as a PINA LabelTensor with the given labels.

    Parameters
    ----------
    requires_grad : bool
        Must be True for the residual objective (we differentiate w.r.t. the
        inputs). Must be False (default) for the relative-L2 metric, which runs
        under torch.no_grad().
    """
    gen = None
    if seed is not None:
        gen = torch.Generator().manual_seed(seed)

    cols = []
    for lo, hi in domain_ranges:
        u01 = torch.rand(n_val, 1, generator=gen)
        cols.append(lo + (hi - lo) * u01)
    raw = torch.cat(cols, dim=1)
    if requires_grad:
        raw.requires_grad_(True)
    return LabelTensor(raw, input_labels)


# ──────────────────────────────────────────────────────────────────────────────
#  Metric 1 — relative L2 error (problems WITH an exact / reference solution)
# ──────────────────────────────────────────────────────────────────────────────

def relative_l2_error(
    model: nn.Module,
    exact_fn: Callable,
    n_val: int,
    input_labels: List[str],
    domain_ranges: List[Tuple[float, float]],
    problem_kwargs: Dict,
    seed: Optional[int] = None,
) -> float:
    """
    Relative L2 error:  ||u_pred - u_exact||_2 / (||u_exact||_2 + eps).

    `exact_fn(coords, **problem_kwargs) -> Tensor (n_val, 1)` where
    `coords` is a dict {label: column_tensor}. This matches the
    exact_solution() signature already used in problems.py.

    Notes
    -----
    * Time is treated as just another input dimension here, which is correct:
      we sample the full space-time box and compare pointwise. (The earlier
      code also did this; the bug was never in relative_l2, only in the
      residual fallback — but we re-implement it here so both metrics share one
      sampling routine and one seed.)
    """
    was_training = model.training
    model.eval()
    with torch.no_grad():
        inp = build_validation_points(
            n_val, input_labels, domain_ranges, seed=seed, requires_grad=False
        )
        u_pred = model(inp)
        u_pred = to_plain_tensor(u_pred)

        coords = {lbl: to_plain_tensor(inp[:, [i]])
                  for i, lbl in enumerate(input_labels)}
        u_exact = to_plain_tensor(exact_fn(coords, **problem_kwargs))

        num = torch.linalg.norm(u_pred.reshape(-1) - u_exact.reshape(-1))
        denom = torch.linalg.norm(u_exact.reshape(-1)) + 1e-10
        rel = float((num / denom).item())

    if was_training:
        model.train()
    return rel


def to_plain_tensor(t) -> torch.Tensor:
    """
    Convert a PINA LabelTensor (or anything tensor-like) to a plain
    torch.Tensor WITHOUT touching its label metadata. This is robust across
    PINA versions, which differ in how/where they store labels (.labels vs
    ._labels vs a per-dimension dict). We never need the labels here — the
    output is a single column we immediately flatten — so we just strip down to
    the underlying tensor data.
    """
    if isinstance(t, torch.Tensor):
        # LabelTensor subclasses torch.Tensor; as_subclass gives a plain view.
        try:
            return t.as_subclass(torch.Tensor)
        except Exception:
            return t.detach().clone().requires_grad_(False) if not t.requires_grad else t
    # Fallback: try to read a .tensor / .data attribute.
    for attr in ("tensor", "data"):
        inner = getattr(t, attr, None)
        if isinstance(inner, torch.Tensor):
            return inner
    raise TypeError(f"Cannot convert {type(t)} to a plain torch.Tensor.")


# ──────────────────────────────────────────────────────────────────────────────
#  Metric 2 — true physics residual (problems WITHOUT an exact solution)
# ──────────────────────────────────────────────────────────────────────────────

def as_output_labeltensor(out, like_input, labels: List[str]):
    """
    Ensure the model output is a LabelTensor carrying `labels` (e.g. ["u"]),
    so the problem's equations can call output_.extract(labels).

    Robust across PINA versions, which differ in how labels are stored/set.
    Strategies, in order:
      1. If `out` is already a LabelTensor with matching labels, return as-is.
      2. Try LabelTensor(tensor, labels) constructor.
      3. Try setting the `.labels` property on the tensor.
      4. As a last resort, build via the same class as `like_input`.
    """
    plain = out.as_subclass(torch.Tensor) if hasattr(out, "as_subclass") else out

    # 1. already labelled correctly?
    cur = getattr(out, "labels", None)
    if cur is not None:
        try:
            if list(cur) == list(labels):
                return out
        except TypeError:
            pass

    # 2. direct constructor
    try:
        return LabelTensor(plain, labels)
    except Exception:
        pass

    # 3. set .labels on a LabelTensor view
    try:
        lt = plain.as_subclass(LabelTensor)
        lt.labels = labels
        return lt
    except Exception:
        pass

    # 4. mimic the input's class
    try:
        return type(like_input)(plain, labels)
    except Exception:
        # give up: return plain tensor; the equation may still work if it does
        # not rely on labels.
        return plain


def pde_residual_objective(
    model: nn.Module,
    problem,
    n_val: int,
    input_labels: List[str],
    domain_ranges: List[Tuple[float, float]],
    seed: Optional[int] = None,
    bc_weight: float = 1.0,
    ic_weight: float = 1.0,
) -> float:
    """
    Held-out PHYSICS loss as a proxy objective when no exact solution exists.

    Reconstructs the same loss the PINN was trained on, but on a fresh set of
    validation points:

        L = mean( PDE_residual^2 )
          + ic_weight * mean( IC_residual^2 )
          + bc_weight * mean( BC_residual^2 )

    Each residual is computed by calling the problem's own Equation objects
    (problem.conditions[...].equation), so this is the genuine PDE residual,
    not the output magnitude. A u≡0 network is penalised by the interior term
    (for inhomogeneous PDEs) and, crucially, by the non-zero IC term (e.g.
    Burgers IC u(x,0) = -sin(pi x)).

    Implementation detail
    ---------------------
    We re-discretise the problem to get fresh, labelled sample points per
    condition, then evaluate the model and the condition's equation. This uses
    only the public PINA problem API and does not depend on Trainer internals,
    so it is robust to solver changes.
    """
    was_training = model.training
    model.eval()  # eval mode, but we STILL need grad w.r.t. inputs for derivatives

    # Output variable names (e.g. ["u"]) needed to label the model output so
    # the problem's equations can .extract() them.
    output_variables = getattr(problem, "output_variables", None) or ["u"]

    total = 0.0
    n_terms = 0

    # Prefer an explicit, framework-independent spec that the problem exposes
    # (see SamplingMixin.condition_specs in problems.py). This avoids depending
    # on PINA's private CartesianDomain attribute names.
    specs = None
    if hasattr(problem, "condition_specs"):
        specs = problem.condition_specs()

    conditions = problem.conditions
    for name, condition in conditions.items():
        equation = getattr(condition, "equation", None)
        if equation is None:
            continue

        # Sample points for this condition.
        if specs is not None and name in specs:
            pts = _sample_from_spec(specs[name], n_val, input_labels, seed=seed)
        else:
            domain = getattr(condition, "domain", None)
            pts = _sample_condition_domain(domain, n_val, input_labels, seed=seed) \
                if domain is not None else None
        if pts is None:
            continue
        pts = pts.requires_grad_(True)

        out = model(pts)

        # CRITICAL: the equation does output_.extract(["u"]), which needs the
        # model output to be a *labelled* LabelTensor. A raw FeedForward/Fourier
        # output may not carry output labels, causing
        #   AttributeError: 'LabelTensor' object has no attribute '_labels'
        # PINA's own solver labels the output internally; here (manual residual
        # path) we must do it ourselves. as_output_labeltensor() wraps `out`
        # with the problem's output_variables, robustly across PINA versions.
        out = as_output_labeltensor(out, pts, output_variables)

        # Evaluate the residual via the problem's own equation.
        try:
            residual = equation.residual(pts, out) if hasattr(equation, "residual") \
                else equation(pts, out)
        except TypeError:
            # Some PINA versions wrap the callable differently.
            residual = equation.equation(pts, out)

        res_t = to_plain_tensor(residual)
        term = torch.mean(res_t ** 2)

        weight = 1.0
        lname = name.lower()
        if lname.startswith("ic") or "initial" in lname:
            weight = ic_weight
        elif lname.startswith("bc") or "boundary" in lname:
            weight = bc_weight

        total += weight * float(term.item())
        n_terms += 1

    if was_training:
        model.train()

    if n_terms == 0:
        logger.warning("pde_residual_objective: no evaluable conditions found; "
                       "returning inf so this trial is treated as bad.")
        return float("inf")
    return total


def _sample_from_spec(
    spec: Dict[str, object],
    n: int,
    input_labels: List[str],
    seed: Optional[int] = None,
) -> Optional[LabelTensor]:
    """
    Sample from an explicit, framework-independent condition spec:
        {"x": (-1.0, 1.0), "t": 0.0, ...}
    where a 2-tuple/list means an interval and a scalar means a fixed slice.
    This is what problems.py exposes via condition_specs() and is the
    preferred, robust path.
    """
    gen = None
    if seed is not None:
        gen = torch.Generator().manual_seed(seed)

    cols = []
    for lbl in input_labels:
        s = spec.get(lbl)
        if s is None:
            return None
        if isinstance(s, (list, tuple)) and len(s) == 2:
            lo, hi = float(s[0]), float(s[1])
            u01 = torch.rand(n, 1, generator=gen)
            cols.append(lo + (hi - lo) * u01)
        else:
            cols.append(torch.full((n, 1), float(s)))
    return LabelTensor(torch.cat(cols, dim=1), input_labels)


def _sample_condition_domain(
    domain,
    n: int,
    input_labels: List[str],
    seed: Optional[int] = None,
) -> Optional[LabelTensor]:
    """
    Sample `n` points from a PINA domain (CartesianDomain). Handles both
    interval dims ([lo, hi]) and fixed dims (scalar, e.g. a boundary at x=1.0).

    Returns a LabelTensor ordered to match `input_labels`, or None if the
    domain cannot be introspected (we then skip that condition).
    """
    # CartesianDomain stores its ranges; access defensively across versions.
    ranges = None
    for attr in ("range_", "ranges", "_ranges", "bound", "fixed_"):
        ranges = getattr(domain, attr, None)
        if ranges:
            break
    # PINA CartesianDomain exposes the dict it was built with via .range_
    if ranges is None:
        # Try the constructor dict directly.
        ranges = getattr(domain, "cartesian_bound", None)
    if ranges is None:
        return None

    gen = None
    if seed is not None:
        gen = torch.Generator().manual_seed(seed)

    cols = []
    for lbl in input_labels:
        spec = ranges.get(lbl) if isinstance(ranges, dict) else None
        if spec is None:
            # label not constrained by this domain; sample full unit — but
            # without knowing the range we cannot; bail out.
            return None
        if isinstance(spec, (list, tuple)) and len(spec) == 2:
            lo, hi = float(spec[0]), float(spec[1])
            u01 = torch.rand(n, 1, generator=gen)
            cols.append(lo + (hi - lo) * u01)
        else:
            # fixed value (boundary / initial slice)
            val = float(spec)
            cols.append(torch.full((n, 1), val))
    return LabelTensor(torch.cat(cols, dim=1), input_labels)
