"""
weighting.py  —  loss-weighting strategy factory
=================================================

Maps a search-space scheme name to a PINA weighting object that is passed to
PINN(..., weighting=...). This is what makes weight_scheme an ACTUALLY APPLIED
hyperparameter instead of a logged-but-ignored one.

Confirmed PINA 0.2.6 API (pina.loss):
  - NeuralTangentKernelWeighting(update_every_n_epochs=1, alpha=0.5)
  - SelfAdaptiveWeighting(...)
  - ScalarWeighting / LinearWeighting   (fixed scalar weights)
  - PINN(..., weighting=<obj or None>)

Schemes:
  "fixed"          -> None (PINA uses equal/default weights) — the baseline.
  "ntk"            -> NeuralTangentKernelWeighting  (Wang-NTK 2022): rebalances
                      PDE vs BC/IC terms by NTK trace; helps multi-scale and
                      gradient-pathology problems.
  "self_adaptive"  -> SelfAdaptiveWeighting (McClenny-Braga-Neto 2023):
                      per-term/point trainable weights; helps stiff problems.

Defensive: if a requested scheme's class is missing or its constructor
signature differs in the installed PINA, we fall back to "fixed" and report the
scheme actually used, so a sweep never crashes on the weighting axis.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

logger = logging.getLogger("automl_pinn")


def build_weighting(scheme: str, problem=None) -> Tuple[Optional[object], str]:
    """
    Return (weighting_object_or_None, scheme_actually_used).

    `problem` is accepted for forward-compatibility (some weighting schemes may
    need the condition names), but the current PINA schemes do not require it.
    """
    scheme = (scheme or "fixed").lower()

    if scheme == "fixed":
        return None, "fixed"

    if scheme == "ntk":
        try:
            from pina.loss import NeuralTangentKernelWeighting
            # alpha is the EMA factor for the running weight estimate.
            obj = NeuralTangentKernelWeighting(update_every_n_epochs=10, alpha=0.5)
            return obj, "ntk"
        except (ImportError, AttributeError, TypeError) as exc:
            logger.warning("NTK weighting unavailable (%s); using fixed.", exc)
            return None, "fixed"

    if scheme == "self_adaptive":
        try:
            from pina.loss import SelfAdaptiveWeighting
            obj = SelfAdaptiveWeighting()
            return obj, "self_adaptive"
        except (ImportError, AttributeError, TypeError) as exc:
            logger.warning("SelfAdaptive weighting unavailable (%s); using fixed.", exc)
            return None, "fixed"

    logger.warning("Unknown weight scheme '%s'; using fixed.", scheme)
    return None, "fixed"


# Available scheme names (consumed by SearchSpace default).
AVAILABLE_SCHEMES = ["fixed", "ntk", "self_adaptive"]
