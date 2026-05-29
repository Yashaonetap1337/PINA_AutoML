"""
solvers.py  —  PINN solver-type factory + compatibility filter
==============================================================

Turns the solver TYPE into a searchable axis. Each solver is a technique that
suits a class of PDE (this is the heart of the "feature -> technique" thesis):

  - "pinn"        : baseline PINN (any problem).
  - "causal"      : CausalPINN — causal time-weighting (Wang et al. 2024).
                    Suits convection-/reaction-dominated, time-dependent PDEs
                    (advection, fisher_kpp, ...). REQUIRES TimeDependentProblem.
  - "rba"         : RBAPINN — residual-based attention (Anagnostopoulos 2024).
                    Suits sharp-front / stiff problems (allen_cahn, burgers).
                    Works with any problem.

Compatibility matters: CausalPINN raises ValueError on non-time-dependent
problems, so we must NOT offer it for poisson/laplace/helmholtz. The
`compatible_solvers(features)` helper returns only the solver types that are
valid for a given problem — this is exactly the minimal PDE-aware routing the
user asked for (the router filters out incompatible architectures rather than
forcing a choice).

Confirmed PINA 0.2.x signatures (all share the PINN-style constructor):
  PINN(problem, model, optimizer, scheduler, weighting, loss)
  CausalPINN(..., eps=100)
  RBAPINN(..., eta=0.001, gamma=0.999)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

logger = logging.getLogger("automl_pinn")

# All solver types this project currently supports (first wave).
ALL_SOLVERS = ["pinn", "causal", "rba", "self_adaptive", "gradient"]


def compatible_solvers(features: Dict) -> List[str]:
    """
    Return the subset of ALL_SOLVERS valid for a problem given its
    pde_features(). Compatibility filter:

      - "causal"        : only time-dependent (CausalPINN requires
                          TimeDependentProblem).
      - "gradient"      : only problems with a spatial domain (GradientPINN
                          requires SpatialProblem). All our problems are
                          spatial, so this is effectively always allowed, but
                          the rule is explicit for correctness.
      - "self_adaptive" : any problem.
      - "pinn", "rba"   : any problem.
    """
    has_time = bool(features.get("has_time", False))
    spatial_dim = int(features.get("spatial_dim", 1) or 1)

    allowed = ["pinn", "rba", "self_adaptive"]
    if has_time:
        allowed.insert(1, "causal")
    if spatial_dim >= 1:                 # all our problems are SpatialProblem
        allowed.append("gradient")
    return allowed


def discretise_for_solver(problem, solver_type: str, n_colloc: int,
                          colloc_mode: str = "random",
                          n_time_layers: int = 32) -> None:
    """
    Discretise the problem's domains, with special handling for CausalPINN.

    WHY: CausalPINN sorts collocation points by time, splits them into chunks
    of EQUAL time, and loops over chunks in Python (one residual computation
    per unique time value). With random sampling almost every t is unique, so
    there are ~n_colloc chunks of 1 point each — catastrophically slow (the
    PINA source even comments "this is very bad for GPU").

    Causal training (Wang et al. 2024) assumes a TIME GRID: a modest number of
    ordered time layers (typically 16-100), each with many spatial points. We
    reproduce that: for the causal solver, every domain whose `_range` contains
    a time interval is sampled with `t` on a grid of `n_time_layers` layers and
    the remaining (spatial) variables sampled randomly. This collapses the
    chunk count from ~n_colloc to n_time_layers, giving a large speed-up AND the
    structure the method actually expects.

    For non-causal solvers, the usual uniform discretisation is used.
    """
    if solver_type != "causal":
        problem.discretise_domain(n=n_colloc, mode=colloc_mode, domains="all")
        return

    # Causal: identify the temporal variable name(s).
    time_vars = []
    tdom = getattr(problem, "temporal_domain", None)
    if tdom is not None and hasattr(tdom, "variables"):
        time_vars = list(tdom.variables)
    if not time_vars:
        time_vars = ["t"]

    # spatial points per time layer (keep total ~ n_colloc)
    n_space = max(8, n_colloc // max(1, n_time_layers))

    for dname, dom in problem.domains.items():
        rng = getattr(dom, "_range", {}) or {}
        has_time_interval = any(tv in rng for tv in time_vars)
        if has_time_interval and len(rng) >= 2:
            # PDE-style domain: grid over time, random over space.
            rules = {}
            for var in dom.variables:
                if var in time_vars:
                    rules[var] = {"n": n_time_layers, "mode": "grid"}
                elif var in rng:                  # spatial interval
                    rules[var] = {"n": n_space, "mode": "random"}
            try:
                problem.discretise_domain(sample_rules=rules, domains=[dname])
                continue
            except Exception as exc:
                logger.warning("causal grid sampling failed on '%s' (%s); "
                               "falling back to uniform.", dname, exc)
        # other domains (IC with fixed t, BC with fixed x) -> uniform
        problem.discretise_domain(n=n_colloc, mode=colloc_mode, domains=[dname])


def build_solver(
    solver_type: str,
    problem,
    model,
    optimizer=None,
    scheduler=None,
    weighting=None,
    params: Optional[Dict] = None,
):
    """
    Construct the requested PINA solver. Falls back to plain PINN if the
    requested solver is unavailable or incompatible (logged), so a sweep never
    crashes on the solver axis.

    `params` may carry solver-specific hyperparameters:
      - causal: params["causal_eps"]   (default 100)
      - rba:    params["rba_eta"], params["rba_gamma"] (defaults 1e-3, 0.999)
    """
    params = params or {}
    st = (solver_type or "pinn").lower()

    # common kwargs shared by all three constructors
    common = dict(problem=problem, model=model, optimizer=optimizer,
                  scheduler=scheduler, weighting=weighting)

    if st == "pinn":
        from pina.solver import PINN
        return PINN(**common), "pinn"

    if st == "causal":
        try:
            from pina.solver import CausalPINN
            eps = float(params.get("causal_eps", 100.0))
            return CausalPINN(**common, eps=eps), "causal"
        except (ImportError, ValueError, TypeError) as exc:
            logger.warning("CausalPINN unavailable/incompatible (%s); using PINN.", exc)
            from pina.solver import PINN
            return PINN(**common), "pinn"

    if st == "rba":
        try:
            from pina.solver import RBAPINN
            eta = float(params.get("rba_eta", 1e-3))
            gamma = float(params.get("rba_gamma", 0.999))
            return RBAPINN(**common, eta=eta, gamma=gamma), "rba"
        except (ImportError, ValueError, TypeError) as exc:
            logger.warning("RBAPINN unavailable (%s); using PINN.", exc)
            from pina.solver import PINN
            return PINN(**common), "pinn"

    if st == "gradient":
        try:
            from pina.solver import GradientPINN
            # same constructor as PINN; requires a SpatialProblem.
            return GradientPINN(**common), "gradient"
        except (ImportError, ValueError, TypeError) as exc:
            logger.warning("GradientPINN unavailable/incompatible (%s); using PINN.", exc)
            from pina.solver import PINN
            return PINN(**common), "pinn"

    if st == "self_adaptive":
        # SelfAdaptivePINN has a DIFFERENT constructor: it takes
        # optimizer_model / optimizer_weights (two optimizers), not `optimizer`,
        # and no `scheduler` kwarg in the same form. Build it specially.
        try:
            from pina.solver import SelfAdaptivePINN
            return SelfAdaptivePINN(
                problem=problem, model=model,
                optimizer_model=optimizer,      # reuse the sampled optimizer
                weighting=weighting,
            ), "self_adaptive"
        except (ImportError, ValueError, TypeError) as exc:
            logger.warning("SelfAdaptivePINN unavailable/incompatible (%s); using PINN.", exc)
            from pina.solver import PINN
            return PINN(**common), "pinn"

    logger.warning("Unknown solver_type '%s'; using PINN.", st)
    from pina.solver import PINN
    return PINN(**common), "pinn"
