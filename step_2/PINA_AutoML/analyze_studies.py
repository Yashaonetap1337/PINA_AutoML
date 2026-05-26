"""
analyze_studies.py  —  extract "PDE feature -> best hyperparameters" evidence
=============================================================================

Reads the per-problem Optuna studies produced by run_experiments.py and builds
the cross-problem evidence for the thesis hypothesis: that problems with
different features prefer different hyperparameters.

For each problem it computes:
  1. best metric + best config
  2. hyperparameter importance (Optuna fANOVA, if >=2 completed trials)
  3. preference of the TOP-k% trials for each categorical/boolean axis
     (e.g. "80% of Helmholtz top trials use architecture=fourier")

Then it prints:
  A. a per-problem summary
  B. a CROSS-PROBLEM TABLE of top-trial preferences (architecture, activation,
     lbfgs, weight_scheme) — this is the table that visually demonstrates the
     hypothesis.
  C. optional CSV export for the thesis.

Usage:
    python analyze_studies.py --mode extended --dev
    python analyze_studies.py --mode extended --top_frac 0.2 --csv results.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import logging
from typing import Dict, List, Optional

import optuna

from problems import PROBLEM_REGISTRY

logging.getLogger("optuna").setLevel(logging.WARNING)

# Hyperparameters we report preferences for (categorical/boolean axes carry the
# clearest "feature -> choice" signal).
CATEGORICAL_AXES = ["architecture", "activation", "weight_scheme_requested",
                    "lbfgs_finetune", "optimizer"]
NUMERIC_AXES = ["n_layers", "n_neurons", "lr", "fourier_sigma",
                "fourier_width", "epochs"]


def load_study(problem: str, suffix: str):
    storage = f"sqlite:///logs/{problem}/optuna_{suffix}.db"
    name = f"automl_pinn_{problem}_{suffix}"
    try:
        return optuna.load_study(study_name=name, storage=storage)
    except Exception as exc:
        logging.getLogger("automl_pinn").warning(
            "Could not load study for %s (%s): %s", problem, storage, exc)
        return None


def top_trials(study: optuna.Study, frac: float) -> List[optuna.trial.FrozenTrial]:
    complete = [t for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
                and t.value is not None]
    if not complete:
        return []
    complete.sort(key=lambda t: t.value)            # minimise
    k = max(1, int(len(complete) * frac))
    return complete[:k]


def categorical_preference(trials, axis) -> Dict[str, float]:
    """Fraction of top trials choosing each value of `axis`."""
    counts = collections.Counter()
    n = 0
    for t in trials:
        if axis in t.params:
            counts[str(t.params[axis])] += 1
            n += 1
    if n == 0:
        return {}
    return {k: v / n for k, v in counts.most_common()}


def numeric_summary(trials, axis):
    vals = [t.params[axis] for t in trials if axis in t.params]
    if not vals:
        return None
    vals.sort()
    n = len(vals)
    med = vals[n // 2]
    return (min(vals), med, max(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", nargs="+", default=list(PROBLEM_REGISTRY))
    ap.add_argument("--mode", default="extended",
                    choices=["baseline", "extended", "pde_aware"])
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--top_frac", type=float, default=0.2,
                    help="Fraction of best trials to summarise (default 0.2).")
    ap.add_argument("--csv", type=str, default=None)
    args = ap.parse_args()

    suffix = f"{args.mode}{'_dev' if args.dev else ''}"
    rows = []      # for CSV / cross-table

    print(f"\n{'='*78}\nPER-PROBLEM ANALYSIS  (mode={suffix}, top {args.top_frac:.0%})\n{'='*78}")

    for name in args.problems:
        study = load_study(name, suffix)
        if study is None:
            continue
        tops = top_trials(study, args.top_frac)
        if not tops:
            print(f"\n{name}: no completed trials.")
            continue

        ptype = PROBLEM_REGISTRY[name]["type"]
        best = study.best_trial
        print(f"\n### {name}  ({ptype})")
        print(f"  best metric: {best.value:.4e}")
        print(f"  best config: " + ", ".join(
            f"{k}={v}" for k, v in best.params.items()))

        # importance (needs a few trials)
        try:
            imp = optuna.importance.get_param_importances(study)
            top_imp = list(imp.items())[:4]
            print("  importance: " + ", ".join(f"{k}={v:.2f}" for k, v in top_imp))
        except Exception:
            print("  importance: (insufficient trials)")

        # categorical preferences among top trials
        prefs = {}
        for axis in CATEGORICAL_AXES:
            p = categorical_preference(tops, axis)
            if p:
                prefs[axis] = p
                top_val, top_frac = next(iter(p.items()))
                print(f"  top-trial {axis:24s}: {top_val} ({top_frac:.0%})")

        # numeric medians among top trials
        for axis in NUMERIC_AXES:
            s = numeric_summary(tops, axis)
            if s:
                print(f"  top-trial {axis:24s}: median={s[1]} (range {s[0]}..{s[2]})")

        rows.append({
            "problem": name, "type": ptype,
            "best_metric": f"{best.value:.4e}",
            "arch": next(iter(prefs.get("architecture", {"-": 0})), "-"),
            "activation": next(iter(prefs.get("activation", {"-": 0})), "-"),
            "weight": next(iter(prefs.get("weight_scheme_requested", {"-": 0})), "-"),
            "lbfgs": next(iter(prefs.get("lbfgs_finetune", {"-": 0})), "-"),
        })

    # Cross-problem table — the headline evidence
    if rows:
        print(f"\n{'='*78}\nCROSS-PROBLEM TOP-TRIAL PREFERENCES  (the hypothesis table)\n{'='*78}")
        hdr = f"{'problem':14s} {'type':11s} {'best':11s} {'arch':9s} {'activ':9s} {'weight':14s} {'lbfgs':6s}"
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            print(f"{r['problem']:14s} {r['type']:11s} {r['best_metric']:11s} "
                  f"{r['arch']:9s} {r['activation']:9s} {r['weight']:14s} {r['lbfgs']:6s}")

        if args.csv:
            with open(args.csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"\nCSV written to {args.csv}")

    print("\nInterpretation guide:")
    print("  If the hypothesis holds, problems with the SAME feature cluster on the")
    print("  SAME choices (e.g. high-frequency Helmholtz -> arch=fourier;")
    print("  stiff Allen-Cahn -> lbfgs=True + smooth activation), while easy")
    print("  problems (Poisson/Laplace/Heat) prefer plain MLP + fixed weights.")


if __name__ == "__main__":
    main()
