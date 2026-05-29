"""
callbacks.py  —  Lightning callbacks for AutoML PINN
====================================================

OptunaPruningCallback: the single biggest speed win available. Without it, the
MedianPruner/HyperbandPruner configured in study.py do NOTHING, because Optuna
only prunes when the objective REPORTS intermediate values and CHECKS
should_prune(). This callback wires that into PINA's Lightning Trainer:

  * every `report_every` epochs it reads the current training loss,
  * reports it to the Optuna trial as the intermediate value at that epoch,
  * asks trial.should_prune(); if True, it stops the Trainer early.

Effect: hopeless configurations (diverging / stuck) are killed after a small
fraction of the epoch budget instead of training to completion. On PINN sweeps
this is the 3-5x compute saving noted in the research report.

Robust/defensive: if the trainer's logged metrics don't contain a recognised
loss key (varies across PINA/Lightning versions), the callback simply does
nothing that epoch rather than crashing the trial.
"""

from __future__ import annotations

import logging
from typing import Optional

import optuna

try:
    from pytorch_lightning.callbacks import Callback
except ImportError:  # lightning may be imported under a different path
    from lightning.pytorch.callbacks import Callback

logger = logging.getLogger("automl_pinn")

# Candidate keys under which PINA/Lightning may log the training loss.
_LOSS_KEYS = ("train_loss", "loss", "mean_loss", "train_loss_epoch",
              "total_loss", "train/loss")


class OptunaPruningCallback(Callback):
    """
    Report training loss to an Optuna trial and prune unpromising runs.

    Parameters
    ----------
    trial : optuna.trial.Trial
    report_every : int
        Report/check every N epochs (default 100). Smaller = more responsive
        pruning but slightly more overhead.
    monitor : Optional[str]
        Explicit metric key to monitor. If None, the callback auto-detects the
        first recognised loss key in trainer.callback_metrics.
    """

    def __init__(self, trial, report_every: int = 100, monitor: Optional[str] = None):
        super().__init__()
        self.trial = trial
        self.report_every = max(1, report_every)
        self.monitor = monitor
        self._key = None  # resolved loss key once found

    def _find_loss(self, trainer) -> Optional[float]:
        metrics = getattr(trainer, "callback_metrics", {}) or {}
        if not metrics:
            return None
        # resolve the key once
        if self._key is None:
            if self.monitor and self.monitor in metrics:
                self._key = self.monitor
            else:
                for k in _LOSS_KEYS:
                    if k in metrics:
                        self._key = k
                        break
                if self._key is None:
                    # fall back to any key containing "loss"
                    for k in metrics:
                        if "loss" in k.lower():
                            self._key = k
                            break
        if self._key is None or self._key not in metrics:
            return None
        val = metrics[self._key]
        try:
            return float(val.item() if hasattr(val, "item") else val)
        except (ValueError, TypeError):
            return None

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch
        if epoch % self.report_every != 0:
            return
        loss = self._find_loss(trainer)
        if loss is None:
            return  # nothing recognised to report this epoch

        try:
            self.trial.report(loss, step=epoch)
            if self.trial.should_prune():
                logger.info("Trial %03d | pruned at epoch %d (loss=%.3e)",
                            self.trial.number, epoch, loss)
                trainer.should_stop = True
                # mark so objective can raise TrialPruned after fit returns
                setattr(self.trial, "_pina_pruned", True)
        except Exception as exc:
            # never let monitoring crash a training run
            logger.debug("pruning callback no-op (%s)", exc)
