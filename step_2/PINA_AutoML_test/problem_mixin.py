"""
Problem mixin: framework-independent metadata for AutoML PINN
=============================================================

Adds two capabilities to every PDE problem without touching PINA internals:

  1. condition_specs() -> {condition_name: {label: range_or_fixed}}
     An explicit, plain-Python description of where each condition lives in
     the (space[, time]) box. metrics.pde_residual_objective uses this to
     sample held-out validation points robustly (instead of poking at PINA's
     private CartesianDomain attributes).

  2. pde_features() -> dict
     A first, hand-filled version of the PDE descriptor vector that the
     M3 meta-AutoML layer will consume (report §7). In Step 1 these are filled
     in by hand per problem; later they will be partly auto-extracted
     (meta_features.py via SymPy + a pilot-PINN probe). Having the schema in
     place now means the rest of the pipeline can already log and route on it.

USAGE
-----
Make each problem also inherit from MetadataMixin and set the class-level
attributes it reads (CONDITION_SPECS and PDE_FEATURES), e.g.:

    class BurgersProblem(MetadataMixin, TimeDependentProblem, SpatialProblem):
        CONDITION_SPECS = {
            "pde":      {"x": (-1.0, 1.0), "t": (0.0, 1.0)},
            "ic":       {"x": (-1.0, 1.0), "t": 0.0},
            "bc_left":  {"x": -1.0,        "t": (0.0, 1.0)},
            "bc_right": {"x":  1.0,        "t": (0.0, 1.0)},
        }
        PDE_FEATURES = {...}

MetadataMixin must come FIRST in the MRO so its (concrete) methods are not
shadowed, but it defines no __init__, so it does not interfere with PINA's
problem initialisation.
"""

from __future__ import annotations

from typing import Dict, Optional


# Canonical feature schema (report §7). Keep keys stable: downstream
# meta_predictor.py will one-hot / scale these. Unknown numeric features may be
# None in Step 1 and filled later by the solution-probe.
FEATURE_SCHEMA = [
    # symbol-level (categorical / boolean / int)
    "pde_type",          # {"elliptic","parabolic","hyperbolic","mixed"}
    "linearity",         # {"linear","semilinear","quasilinear","fully_nonlinear"}
    "max_order",         # int
    "has_time",          # bool
    "spatial_dim",       # int
    "has_convection",    # bool
    "has_reaction",      # bool
    "has_diffusion",     # bool
    "has_dispersion",    # bool
    "bc_type",           # {"dirichlet","neumann","robin","periodic","mixed"}
    # numeric (log-scaled when consumed); None if not applicable
    "log10_reynolds",
    "log10_peclet",
    "log10_damkohler",
    "log10_wavenumber",      # log10(k*L)
    "log10_stiffness_ratio",
    "log10_coef_range",      # multi-scale indicator
    "time_horizon",          # T / T_char
    # solution-probe (filled by pilot PINN in M3); None in Step 1
    "fourier_spectrum_decay",
    "max_grad_ratio",
    "residual_imbalance",
]


class MetadataMixin:
    """Provides condition_specs() and pde_features() from class attributes."""

    # Subclasses override these.
    CONDITION_SPECS: Optional[Dict[str, Dict[str, object]]] = None
    PDE_FEATURES: Optional[Dict[str, object]] = None

    def condition_specs(self) -> Dict[str, Dict[str, object]]:
        if self.CONDITION_SPECS is None:
            raise NotImplementedError(
                f"{type(self).__name__} must set CONDITION_SPECS "
                "(see problem_mixin.py docstring)."
            )
        return self.CONDITION_SPECS

    def pde_features(self) -> Dict[str, object]:
        """Return the descriptor dict, validated against FEATURE_SCHEMA."""
        if self.PDE_FEATURES is None:
            raise NotImplementedError(
                f"{type(self).__name__} must set PDE_FEATURES."
            )
        feats = dict(self.PDE_FEATURES)
        # Fill any missing schema keys with None so the vector is always
        # the same length / order downstream.
        for key in FEATURE_SCHEMA:
            feats.setdefault(key, None)
        # Inject runtime coefficient-derived numbers if the subclass computes
        # them (optional hook).
        if hasattr(self, "_dynamic_features"):
            feats.update(self._dynamic_features())
        return feats

    def feature_vector(self) -> Dict[str, object]:
        """Schema-ordered view of pde_features() (dict preserves order)."""
        feats = self.pde_features()
        return {k: feats.get(k) for k in FEATURE_SCHEMA}
