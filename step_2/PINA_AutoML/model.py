"""
Search space definition and model builder.
===========================================
M2 extension: the search space is now CONDITIONAL and much larger, but every
new axis is OPTIONAL and gated by a flag/range so the original narrow space is
recoverable exactly (use SearchSpace.baseline() for the old behaviour). This
matters because the thesis needs the narrow "vanilla AutoML" run as a baseline
to compare the PDE-aware extended search against.

New axes (report §2 "extended search space"):
  - architecture        : {plain, fourier}     (Fourier feature input embedding)
  - fourier_sigma       : log-uniform scale for the random Fourier B matrix
  - fourier_width       : Fourier embedding output width (even)
  - activation          : extended set (tanh/sin/softplus/silu/gelu)
  - omega0              : frequency scale for the first layer (SIREN-style)
  - n_layers / n_neurons: wider ranges
  - lr / epochs         : wider ranges (epochs up to tens of thousands)
  - lbfgs_finetune      : whether to add an L-BFGS polishing phase after Adam
  - weight_scheme       : loss-weighting strategy hook (consumed in objective)

The builder returns (model, params) where `params` is a flat dict logged to
Optuna. Conditional params that were not sampled are simply absent from the
dict (TPE handles this tree structure natively).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from optuna.trial import Trial
from pina.model import FeedForward

from activations import ACTIVATION_MAP

# Prefer PINA's native Fourier feature embedding (keeps the thesis narrative
# "built on PINA" and guarantees correct LabelTensor/autograd integration).
# Fall back to the self-contained torch implementation only if the import
# fails (e.g. a PINA version where it lives elsewhere). We try a few known
# locations across PINA 0.2.x.
_PINA_FOURIER = None
for _path in (
    "pina.model.block",                     # confirmed location in PINA 0.2.6
    "pina.model.block.fourier_block",
    "pina.model.layers",
    "pina.model",
):
    try:
        _mod = __import__(_path, fromlist=["FourierFeatureEmbedding"])
        _PINA_FOURIER = getattr(_mod, "FourierFeatureEmbedding")
        break
    except (ImportError, AttributeError):
        continue
USING_PINA_FOURIER = _PINA_FOURIER is not None


# ──────────────────────────────────────────────────────────────────────────────
#  Fourier feature embedding (self-contained; no dependence on PINA internals)
# ──────────────────────────────────────────────────────────────────────────────

class FourierFeatures(nn.Module):
    """
    Random Fourier feature embedding (Tancik et al. 2020; Wang-Perdikaris 2021).

        gamma(v) = [cos(2*pi * v @ B), sin(2*pi * v @ B)]

    where B ~ N(0, sigma^2) of shape (input_dim, n_features). The embedding
    maps an `input_dim`-vector to a `2*n_features`-vector that makes the NTK
    stationary and mitigates spectral bias, which is what lets PINNs fit
    high-frequency targets (Helmholtz with large k, multi-scale problems).

    B is fixed (not trained) by default, matching the standard formulation.
    """

    def __init__(self, input_dim: int, n_features: int = 64,
                 sigma: float = 1.0, trainable_B: bool = False):
        super().__init__()
        B = torch.randn(input_dim, n_features) * sigma
        if trainable_B:
            self.B = nn.Parameter(B)
        else:
            self.register_buffer("B", B)
        self.out_dim = 2 * n_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (x @ self.B)
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


class FourierFFN(nn.Module):
    """
    Fourier embedding followed by a plain FeedForward trunk.

    This is the SELF-CONTAINED FALLBACK used only when PINA's native
    FourierFeatureEmbedding cannot be imported/constructed. When the native
    block is available, build_fourier_model() uses it instead (see below).
    """

    def __init__(self, input_dim: int, output_dim: int,
                 layers: List[int], func: type,
                 n_features: int, sigma: float, trainable_B: bool = False):
        super().__init__()
        self.embedding = FourierFeatures(input_dim, n_features, sigma, trainable_B)
        self.trunk = FeedForward(
            input_dimensions=self.embedding.out_dim,
            output_dimensions=output_dim,
            layers=layers,
            func=func,
        )

    def forward(self, x):
        # x may be a LabelTensor (subclass of torch.Tensor). Embedding is a
        # plain tensor op; we then hand a plain tensor to the trunk.
        x_raw = x.as_subclass(torch.Tensor) if hasattr(x, "as_subclass") else x
        emb = self.embedding(x_raw)
        return self.trunk(emb)


# ──────────────────────────────────────────────────────────────────────────────
#  Search space
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SearchSpace:
    """
    Hyperparameter search space. The defaults below define the EXTENDED M2
    space. Call SearchSpace.baseline() to get the original narrow M1 space for
    the vanilla-AutoML baseline comparison.
    """
    # architecture
    n_layers_min: int = 2
    n_layers_max: int = 8
    n_neurons_min: int = 16
    n_neurons_max: int = 200          # raised (old best Poisson used 188)
    activations: List[str] = field(
        default_factory=lambda: ["tanh", "sin", "softplus", "silu", "gelu"]
    )
    architectures: List[str] = field(
        # Fourier TEMPORARILY DISABLED (2026-05: it dominated the TPE search on
        # smooth low-frequency problems and gave worse results while being
        # slower). All Fourier code below is kept intact; to re-enable, restore
        # this to ["plain", "fourier"] (and it will be reintroduced selectively
        # via the PDE-aware router for high-frequency problems like Helmholtz).
        default_factory=lambda: ["plain", "fourier"]
    )
    # Fourier feature embedding. fourier_width = embedding OUTPUT width
    # (even; PINA packs cos/sin pairs into this width). Trunk input == this.
    fourier_sigma_min: float = 0.5
    fourier_sigma_max: float = 30.0
    fourier_width_min: int = 32
    fourier_width_max: int = 256
    # optimisation — adamw restored (old best Laplace used adamw).
    optimizers: List[str] = field(default_factory=lambda: ["adam", "adamw"])
    lr_min: float = 1e-4
    lr_max: float = 5e-3
    epochs_min: int = 700             # production epochs (was 5000-30000)
    epochs_max: int = 1000
    epochs_step: int = 100
    # collocation sampling — LHS restored (old best Laplace used 'lh').
    collocation_modes: List[str] = field(
        default_factory=lambda: ["random", "lh", "chebyshev"]
    )
    # L-BFGS: restored OLD two-phase logic (Adam for `changing_point` fraction
    # of epochs, then a real L-BFGS phase for the rest). This is what reached
    # ~1e-4 on the smooth problems. Ranges below are searched only when
    # lbfgs_finetune is True.
    lbfgs_finetune_options: List[bool] = field(
        default_factory=lambda: [False, True]
    )
    lbfgs_changing_point_min: float = 0.5
    lbfgs_changing_point_max: float = 0.9
    lbfgs_lr_min: float = 0.01
    lbfgs_lr_max: float = 1.0
    # loss weighting strategy (consumed in objective.py via weighting.py).
    # Names match what PINA actually provides: fixed / ntk / self_adaptive.
    weight_schemes: List[str] = field(
        default_factory=lambda: ["fixed", "ntk", "self_adaptive"]
    )
    # SOLVER TYPE — the technique axis (pinn / causal / rba). The router (or
    # the compatibility filter) narrows this per problem; "causal" is only
    # offered to time-dependent problems. Solver-specific sub-params below are
    # sampled only when the corresponding solver is selected.
    solver_types: List[str] = field(
        default_factory=lambda: ["pinn", "rba", "self_adaptive", "gradient"]
    )
    rba_eta_min: float = 1e-4
    rba_eta_max: float = 1e-2
    rba_gamma_min: float = 0.9
    rba_gamma_max: float = 0.999
    # RAR / R3 adaptive collocation refinement (Daw 2023). When on, an
    # R3Refinement callback periodically retains high-residual points and
    # resamples the rest — concentrating points in sharp-front regions. Helps
    # allen_cahn / burgers; useless for smooth problems (the contrast we want).
    rar_options: List[bool] = field(default_factory=lambda: [False])
    rar_every_min: int = 100
    rar_every_max: int = 500
    # β-curriculum (Krishnapriyan 2021): progressively increase the dominant
    # coefficient (e.g. advection c, fisher r) so the network learns easy
    # versions first and uses them as initialization for the harder target.
    # The technique-of-choice for convection-dominated PDEs. Only applies to
    # problems with a known curriculable coefficient (advection, fisher_kpp,
    # convection_diffusion). For others, the axis is a no-op.
    # NOTE: curriculum is DEFAULT OFF here — its current implementation has a
    # tensor-labels conflict on stage transitions that crashes ~half of trials.
    # Enable via the --use_curriculum CLI flag (forces [True]) when running
    # focused experiments on curriculable problems with a fresh storage.
    curriculum_options: List[bool] = field(default_factory=lambda: [False])
    curriculum_stages_min: int = 2
    curriculum_stages_max: int = 4
    # SIREN-style initialization (Sitzmann 2020). Only meaningful for the
    # sin activation. For other activations the option is a no-op. Helps
    # high-frequency targets (canonical advection / wave_hard / helmholtz_hard
    # rescue, complementary to Fourier features).
    siren_options: List[bool] = field(default_factory=lambda: [False, True])
    siren_omega0_min: float = 5.0
    siren_omega0_max: float = 60.0

    @classmethod
    def baseline(cls) -> "SearchSpace":
        """The original narrow M1 search space (vanilla AutoML baseline)."""
        return cls(
            n_layers_min=2, n_layers_max=6,
            n_neurons_min=32, n_neurons_max=128,
            activations=["tanh", "sin", "softplus"],
            architectures=["plain", "fourier"],
            optimizers=["adam"],
            lr_min=1e-4, lr_max=5e-3,
            epochs_min=500, epochs_max=1000, epochs_step=100,
            lbfgs_finetune_options=[False],
            weight_schemes=["fixed"],
            solver_types=["pinn"],          # baseline = plain PINN only
        )

    @classmethod
    def extended(cls) -> "SearchSpace":
        """The full M2 extended search space (same as the default constructor;
        provided as a named alias so the three modes read symmetrically)."""
        return cls()

    @classmethod
    def dev(cls) -> "SearchSpace":
        """
        FAST development space for quick hypothesis checks (NOT for final
        results). Same axes as the extended space, but epochs compressed to
        1000-2000 and Fourier feature count capped, so a trial finishes in
        seconds-to-a-minute. Use --dev on the CLI. Production runs use
        extended()/baseline() with their full epoch budgets.
        """
        ss = cls()                       # start from full extended space
        ss.epochs_min = 1000
        ss.epochs_max = 2000
        ss.epochs_step = 250
        ss.fourier_width_max = 128       # cheaper embeddings while iterating
        return ss

    def with_epochs(self, lo: int, hi: int, step: int = None) -> "SearchSpace":
        """Return a copy with the epoch range overridden (convenience)."""
        import copy
        ss = copy.deepcopy(self)
        ss.epochs_min, ss.epochs_max = lo, hi
        if step:
            ss.epochs_step = step
        return ss


# ──────────────────────────────────────────────────────────────────────────────
#  Model builder
# ──────────────────────────────────────────────────────────────────────────────

class _PINAFourierFFN(nn.Module):
    """Wrap PINA's native FourierFeatureEmbedding + a FeedForward trunk."""
    def __init__(self, embedding: nn.Module, trunk: nn.Module):
        super().__init__()
        self.embedding = embedding
        self.trunk = trunk

    def forward(self, x):
        return self.trunk(self.embedding(x))


def apply_siren_init(model: nn.Module, omega_0: float = 30.0) -> int:
    """
    SIREN-style initialization (Sitzmann et al. 2020, NeurIPS).

    For sin-activation networks, default PyTorch init fails: forward
    activations are uniform but BACKWARD gradients explode/vanish through
    sin layers. SIREN proposes:

      - first layer:   W ~ U(-1/n_in, +1/n_in)
      - hidden layers: W ~ U(-sqrt(6/n_in) / omega_0, +sqrt(6/n_in) / omega_0)

    This preserves activation/gradient norms and lets the network represent
    high-frequency targets (canonical for our high-c advection / wave_hard /
    helmholtz_hard cases). The forward pass already applies `sin(W x + b)`
    inside FeedForward; SIREN only changes the initialisation of W.

    Walks the model's submodules and reinit all nn.Linear layers found.
    Defensive: if no Linear layers found (unusual), returns 0.

    Returns the number of Linear layers reinitialised.
    """
    import math as _math
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not linears:
        return 0
    # First layer: 1/n_in
    first = linears[0]
    n_in_first = first.in_features
    with torch.no_grad():
        first.weight.uniform_(-1.0 / n_in_first, 1.0 / n_in_first)
        if first.bias is not None:
            first.bias.zero_()
    # Hidden + output layers: sqrt(6/n_in)/omega_0
    for lyr in linears[1:]:
        n_in = lyr.in_features
        bound = _math.sqrt(6.0 / n_in) / omega_0
        with torch.no_grad():
            lyr.weight.uniform_(-bound, bound)
            if lyr.bias is not None:
                lyr.bias.zero_()
    return len(linears)


def build_fourier_model(input_dim, output_dim, layers, func, fourier_width, sigma):
    """
    Build a Fourier-embedded model using PINA's native FourierFeatureEmbedding.

    Confirmed API (PINA 0.2.6):
        FourierFeatureEmbedding(input_dimension, output_dimension, sigma)
      - returns a LabelTensor of width == output_dimension
      - so the trunk's input width is exactly `fourier_width`.

    `fourier_width` is the embedding output width (even number; the cos/sin
    pairs are packed by PINA into this width). Returns (model, backend_str).

    If the native block is unavailable (older/newer PINA), falls back to the
    self-contained FourierFFN so the pipeline never breaks.
    """
    if USING_PINA_FOURIER:
        try:
            emb = _PINA_FOURIER(
                input_dimension=input_dim,
                output_dimension=fourier_width,
                sigma=sigma,
            )
            trunk = FeedForward(
                input_dimensions=fourier_width,
                output_dimensions=output_dim,
                layers=layers,
                func=func,
            )
            return _PINAFourierFFN(emb, trunk), "pina"
        except (TypeError, ValueError) as exc:  # signature mismatch -> fallback
            import logging
            logging.getLogger("automl_pinn").warning(
                "Native FourierFeatureEmbedding construction failed (%s); "
                "falling back to custom implementation.", exc)

    # Fallback: custom embedding. It produces 2*n_features columns, so to match
    # the requested total width we pass n_features = fourier_width // 2.
    model = FourierFFN(
        input_dim=input_dim, output_dim=output_dim,
        layers=layers, func=func,
        n_features=max(1, fourier_width // 2), sigma=sigma, trainable_B=False,
    )
    return model, "custom"


def build_model(
    trial: Trial,
    search_space: SearchSpace,
    input_dim: int = 2,
    output_dim: int = 1,
) -> Tuple[nn.Module, Dict]:
    """
    Build a model from an Optuna trial. Returns (model, params).

    The conditional structure: architecture is sampled first; Fourier-specific
    hyperparameters are only sampled when architecture == "fourier", which TPE
    represents natively as a tree.
    """
    ss = search_space

    n_layers  = trial.suggest_int("n_layers", ss.n_layers_min, ss.n_layers_max)
    n_neurons = trial.suggest_int("n_neurons", ss.n_neurons_min,
                                  ss.n_neurons_max, step=4)
    activation = trial.suggest_categorical("activation", ss.activations)
    optimizer  = trial.suggest_categorical("optimizer", ss.optimizers)
    epochs     = trial.suggest_int("epochs", ss.epochs_min, ss.epochs_max,
                                   step=ss.epochs_step)
    architecture = trial.suggest_categorical("architecture", ss.architectures)

    # Collocation sampling mode (random / Latin-Hypercube), restored from the
    # old version where 'lh' helped the smooth elliptic problems.
    colloc_modes = getattr(ss, "collocation_modes", None) or ["random"]
    colloc_mode = trial.suggest_categorical("colloc_mode", colloc_modes)

    func = ACTIVATION_MAP[activation]
    layers = [n_neurons] * n_layers

    params: Dict = {
        "n_layers": n_layers,
        "n_neurons": n_neurons,
        "activation": activation,
        "optimizer": optimizer,
        "epochs": epochs,
        "architecture": architecture,
        "colloc_mode": colloc_mode,
    }

    # OLD-STYLE two-phase L-BFGS parameters. Only sampled when L-BFGS is on,
    # so TPE keeps them in a sub-tree. objective.py reads these to split epochs
    # into an Adam phase and a real L-BFGS phase.
    lbfgs_opts = getattr(ss, "lbfgs_finetune_options", [False])
    use_lbfgs = trial.suggest_categorical("lbfgs_finetune", lbfgs_opts) \
        if len(lbfgs_opts) > 1 else lbfgs_opts[0]
    params["lbfgs_finetune"] = use_lbfgs
    if use_lbfgs:
        params["lbfgs_changing_point"] = trial.suggest_float(
            "lbfgs_changing_point",
            getattr(ss, "lbfgs_changing_point_min", 0.5),
            getattr(ss, "lbfgs_changing_point_max", 0.9))
        params["lbfgs_lr"] = trial.suggest_float(
            "lbfgs_lr",
            getattr(ss, "lbfgs_lr_min", 0.01),
            getattr(ss, "lbfgs_lr_max", 1.0), log=True)

    if architecture == "fourier":
        sigma = trial.suggest_float("fourier_sigma", ss.fourier_sigma_min,
                                    ss.fourier_sigma_max, log=True)
        # Embedding output width (even, step 8 keeps it divisible by 2).
        fwidth = trial.suggest_int("fourier_width", ss.fourier_width_min,
                                   ss.fourier_width_max, step=8)
        model, backend = build_fourier_model(
            input_dim, output_dim, layers, func, fwidth, sigma)
        params["fourier_sigma"] = sigma
        params["fourier_width"] = fwidth
        params["fourier_backend"] = backend       # "pina" or "custom"
    else:
        model = FeedForward(
            input_dimensions=input_dim,
            output_dimensions=output_dim,
            layers=layers,
            func=func,
        )

    # SOLVER TYPE (technique axis). The list in ss.solver_types is assumed to
    # already be compatibility-filtered (objective narrows it per problem).
    solver_opts = getattr(ss, "solver_types", None) or ["pinn"]
    solver_type = trial.suggest_categorical("solver_type", solver_opts) \
        if len(solver_opts) > 1 else solver_opts[0]
    params["solver_type"] = solver_type
    if solver_type == "rba":
        params["rba_eta"] = trial.suggest_float(
            "rba_eta", getattr(ss, "rba_eta_min", 1e-4),
            getattr(ss, "rba_eta_max", 1e-2), log=True)
        params["rba_gamma"] = trial.suggest_float(
            "rba_gamma", getattr(ss, "rba_gamma_min", 0.9),
            getattr(ss, "rba_gamma_max", 0.999))

    params["total_params"] = sum(p.numel() for p in model.parameters())

    # RAR / R3 adaptive refinement (orthogonal to solver type). Sampled here so
    # it appears in the trial params; objective.py builds the R3 callback.
    rar_opts = getattr(ss, "rar_options", [False])
    use_rar = trial.suggest_categorical("use_rar", rar_opts) \
        if len(rar_opts) > 1 else rar_opts[0]
    params["use_rar"] = use_rar
    if use_rar:
        params["rar_every"] = trial.suggest_int(
            "rar_every", getattr(ss, "rar_every_min", 100),
            getattr(ss, "rar_every_max", 500), step=50)

    # β-curriculum option (used only by curriculable problems; objective.py
    # checks the problem and falls back to ordinary training otherwise).
    curr_opts = getattr(ss, "curriculum_options", [False])
    use_curriculum = trial.suggest_categorical("use_curriculum", curr_opts) \
        if len(curr_opts) > 1 else curr_opts[0]
    params["use_curriculum"] = use_curriculum
    if use_curriculum:
        params["curriculum_stages"] = trial.suggest_int(
            "curriculum_stages",
            getattr(ss, "curriculum_stages_min", 2),
            getattr(ss, "curriculum_stages_max", 4))

    # SIREN init (Sitzmann 2020). Only applied when activation == 'sin' AND
    # use_siren=True. For other activations the toggle is sampled (so TPE
    # explores it uniformly), but the init is skipped (no-op).
    siren_opts = getattr(ss, "siren_options", [False])
    use_siren = trial.suggest_categorical("use_siren", siren_opts) \
        if len(siren_opts) > 1 else siren_opts[0]
    params["use_siren"] = use_siren
    if use_siren and params["activation"] == "sin":
        omega0 = trial.suggest_float(
            "siren_omega0", getattr(ss, "siren_omega0_min", 5.0),
            getattr(ss, "siren_omega0_max", 60.0))
        params["siren_omega0"] = omega0
        try:
            n_reinit = apply_siren_init(model, omega_0=omega0)
            params["siren_layers_reinit"] = n_reinit
        except Exception as exc:
            import logging
            logging.getLogger("automl_pinn").warning(
                "SIREN init failed (%s); using default init.", exc)
            params["siren_layers_reinit"] = 0

    return model, params
