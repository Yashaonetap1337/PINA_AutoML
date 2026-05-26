"""
Reproducibility utilities.
==========================
Centralised seeding so every Optuna trial is reproducible across
Python / NumPy / PyTorch / Lightning. Call `seed_everything(seed)` at the
start of each trial (objective.py does this using trial.number as offset).

Full bit-for-bit determinism on GPU is NOT guaranteed (some CUDA kernels are
non-deterministic), which is why the experimental protocol uses several seeds
and reports variance rather than relying on a single deterministic run.
See report risk row "Reproducibility of trials through PyTorch + CUDA".
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int = 42, deterministic: bool = False) -> int:
    """
    Seed all RNGs. Returns the seed actually used (convenience for logging).

    Parameters
    ----------
    seed : int
        Base seed.
    deterministic : bool
        If True, request deterministic CUDA algorithms. This is slower and may
        raise for ops without a deterministic implementation, so it is OFF by
        default and only switched on for the "reference" reproducibility runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        if deterministic:
            # Needed for some cublas ops to behave deterministically.
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        # torch not installed in this environment (e.g. docs build) — fine.
        pass

    # Lightning's own helper covers worker seeding for dataloaders.
    try:
        import pytorch_lightning as pl

        pl.seed_everything(seed, workers=True)
    except ImportError:
        pass

    return seed
