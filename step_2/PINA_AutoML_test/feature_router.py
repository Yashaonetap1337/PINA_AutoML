"""
feature_router.py  —  PDE-aware determiner of search-space restrictions
=======================================================================

This is the SEED of the thesis's core contribution: the PDE-aware layer.

Given a problem's descriptor vector (problem.pde_features(), see
problem_mixin.py), the router decides which region of the extended search space
is worth exploring for THIS class of PDE, and returns a narrowed SearchSpace
plus a set of "priors" (techniques to enable/prefer).

In M2 the routing is RULE-BASED: the rules encode the failure-mode -> technique
mapping established in the literature (report §3 "failure modes" and §2
"extended search space"), e.g.:
  - high wavenumber / high-frequency target  -> enable Fourier features, prefer sin
  - convection-dominated (hyperbolic, has_convection, large Peclet)
                                              -> prefer causal/curriculum (flagged),
                                                 narrower lr, more epochs
  - stiff reaction (large Damkohler / small eps)
                                              -> prefer L-BFGS polish, smooth acts
  - simple elliptic/parabolic (linear, low freq)
                                              -> plain MLP suffices, fewer epochs

In M3 this rule table is REPLACED/AUGMENTED by a learned predictor trained on
(pde_features -> best_config) pairs collected from the flat extended-space
sweeps. The interface (route(features) -> RoutingDecision) stays the same, so
the rest of the pipeline does not change when we swap rules for a model.

DESIGN PRINCIPLE: the router only ever NARROWS or RE-PRIORITISES the extended
space; it never invents hyperparameters outside it. This keeps the flat
extended-space sweep a valid superset baseline, so any speed-up from routing is
measured honestly (report: "meta-warm-start saves X% trials to reach Y% L2RE").
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from model import SearchSpace

logger = logging.getLogger("automl_pinn")


@dataclass
class RoutingDecision:
    """What the router decides for a given PDE."""
    search_space: SearchSpace
    # Soft priors: techniques to enable/prefer (consumed by objective/study as
    # warm-start hints; not all are wired into training yet in M2).
    priors: Dict[str, object] = field(default_factory=dict)
    # Human-readable explanation (goes into logs and the thesis tables).
    rationale: List[str] = field(default_factory=list)

    def explain(self) -> str:
        return " | ".join(self.rationale) if self.rationale else "(no rules fired)"


# ──────────────────────────────────────────────────────────────────────────────
#  Helpers to read features safely
# ──────────────────────────────────────────────────────────────────────────────

def _get(features: Dict, key: str, default=None):
    v = features.get(key, default)
    return default if v is None else v


# ──────────────────────────────────────────────────────────────────────────────
#  The router
# ──────────────────────────────────────────────────────────────────────────────

def route(features: Dict[str, object]) -> RoutingDecision:
    """
    Map a PDE descriptor to a narrowed SearchSpace + technique priors.

    Starts from the full extended space and applies rules that each either
    narrow a range or set a prior. Rules are independent and additive; the
    rationale records which fired.
    """
    ss = SearchSpace()                      # start from full extended space
    priors: Dict[str, object] = {}
    why: List[str] = []

    pde_type   = _get(features, "pde_type", "unknown")
    linearity  = _get(features, "linearity", "linear")
    has_time   = bool(_get(features, "has_time", False))
    has_conv   = bool(_get(features, "has_convection", False))
    has_react  = bool(_get(features, "has_reaction", False))
    log_wave   = _get(features, "log10_wavenumber", None)
    log_peclet = _get(features, "log10_peclet", None)
    log_damk   = _get(features, "log10_damkohler", None)
    log_stiff  = _get(features, "log10_stiffness_ratio", None)

    # ---- Rule 1: high-frequency target -> (Fourier currently disabled) -------
    # log10_wavenumber for k*L; ~0.5 corresponds to k*L ~ pi (one mode); larger
    # means several spatial oscillations, where plain MLPs suffer spectral bias.
    # NOTE: Fourier embedding is TEMPORARILY DISABLED globally (see model.py).
    # While disabled, the high-frequency rule falls back to sin activations
    # (the next-best mitigation for spectral bias). To restore the Fourier
    # routing, re-enable architectures=["fourier"] here AND in model.py.
    if log_wave is not None and log_wave >= 0.5:
        # ss.architectures = ["fourier"]   # <- re-enable when Fourier is back
        ss.activations = ["sin", "tanh"]
        priors["use_fourier"] = True       # prior kept for when Fourier returns
        why.append(f"high wavenumber (log10 k*L={log_wave:.2f}) -> sin activations "
                   f"(Fourier disabled for now)")
    elif log_wave is not None:
        # low frequency: plain MLP is enough
        ss.architectures = ["plain"]
        why.append(f"low wavenumber (log10 k*L={log_wave:.2f}) -> plain MLP")

    # ---- Rule 2: convection-dominated -> causal/curriculum prior -------------
    convective = has_conv or (pde_type == "hyperbolic")
    strong_conv = (log_peclet is not None and log_peclet >= 3.0)
    if convective:
        priors["prefer_causal"] = True
        if has_time:
            why.append("convective + time-dependent -> prefer causal training "
                       "(prior); widen epochs")
            ss.epochs_min = max(ss.epochs_min, 10000)
        if strong_conv:
            priors["prefer_curriculum"] = True
            ss.lr_max = min(ss.lr_max, 2e-3)        # large-Peclet: smaller lr
            why.append(f"strong convection (log10 Pe={log_peclet:.2f}) -> "
                       f"curriculum prior, cap lr<=2e-3")

    # ---- Rule 3: stiff reaction -> L-BFGS polish + smooth activations --------
    stiff = (log_stiff is not None and log_stiff >= 1.0) or \
            (log_damk is not None and log_damk >= 2.0)
    if has_react and stiff:
        ss.lbfgs_finetune_options = [True]              # force L-BFGS polish
        ss.activations = [a for a in ss.activations
                          if a in ("tanh", "softplus", "silu")] or ["tanh"]
        priors["force_lbfgs"] = True
        why.append("stiff reaction -> force L-BFGS polish, smooth activations")

    # ---- Rule 4: simple linear elliptic/parabolic -> trim budget -------------
    simple = (linearity == "linear" and not convective
              and (log_wave is None or log_wave < 0.5)
              and pde_type in ("elliptic", "parabolic"))
    if simple:
        ss.n_layers_max = min(ss.n_layers_max, 6)
        ss.epochs_max = min(ss.epochs_max, 15000)
        ss.weight_schemes = ["fixed"]                   # no fancy weighting needed
        why.append("simple linear problem -> trim depth/epochs, fixed weights")

    # ---- Rule 5: nonlinear -> keep loss weighting options open ---------------
    if linearity in ("semilinear", "quasilinear", "fully_nonlinear"):
        if "ntk" not in ss.weight_schemes:
            ss.weight_schemes = list({*ss.weight_schemes, "ntk", "self_adaptive"})
        why.append(f"{linearity} -> keep NTK/self-adaptive weighting in play")

    # ---- Rule 6: solver compatibility filter (minimal PDE-aware role) --------
    # Remove solver types that are invalid for this problem (e.g. CausalPINN
    # only works on time-dependent problems). This never forces a solver — it
    # only drops incompatible ones, exactly as requested.
    try:
        from solvers import compatible_solvers
        allowed = compatible_solvers(features)
        ss.solver_types = [s for s in ss.solver_types if s in allowed] or ["pinn"]
        why.append(f"compatible solvers -> {ss.solver_types}")
    except Exception:
        pass

    decision = RoutingDecision(search_space=ss, priors=priors, rationale=why)
    logger.info("Router: %s", decision.explain())
    return decision


def route_problem(problem) -> RoutingDecision:
    """Convenience: route directly from a problem instance."""
    return route(problem.pde_features())
