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
ALL_SOLVERS = ["pinn", "rba", "self_adaptive", "gradient"]


def compatible_solvers(features: Dict) -> List[str]:
    """
    Return the subset of ALL_SOLVERS valid for a problem given its
    pde_features(). Compatibility filter:

      - "gradient"      : only problems with a spatial domain (GradientPINN
                          requires SpatialProblem). All our problems are
                          spatial, so this is effectively always allowed.
      - "self_adaptive" : any problem.
      - "pinn", "rba"   : any problem.

    (CausalPINN was REMOVED: numerically unstable on stiff problems (NaN
    blow-ups on advection_hard even with safe eps + clipped lr), and its
    profile task — Allen-Cahn — was already solved better in our setup via
    Fourier+L-BFGS. For convection-dominated tasks we use β-curriculum
    instead — see objective.py.)
    """
    spatial_dim = int(features.get("spatial_dim", 1) or 1)
    allowed = ["pinn", "rba", "self_adaptive"]
    if spatial_dim >= 1:
        allowed.append("gradient")
    return allowed


def discretise_for_solver(problem, solver_type: str, n_colloc: int,
                          colloc_mode: str = "random",
                          n_time_layers: int = 32) -> None:
    """
    Discretise the problem's domains with the chosen collocation mode.

    NOTE on chebyshev/grid: PINA samples these PER-VARIABLE and combines, giving
    n**d points (d = #input vars). To keep the total near n_colloc we pass the
    d-th root of n_colloc for those modes (e.g. 2D, n_colloc=2000 -> n≈44 per
    axis -> ~1936 points), instead of n_colloc**d which would blow up memory.
    """
    mode = colloc_mode or "random"
    n = n_colloc
    if mode in ("chebyshev", "grid"):
        d = 2
        try:
            d = max(1, len(getattr(problem, "input_variables", ["x", "t"])))
        except Exception:
            pass
        n = max(2, int(round(n_colloc ** (1.0 / d))))
    problem.discretise_domain(n=n, mode=mode, domains="all")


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
