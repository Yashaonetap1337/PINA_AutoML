"""
analysis.py  —  Cross-PDE hyperparameter analysis
===================================================
Run AFTER all Optuna studies have finished.

Usage:
    python analysis.py                    # reads all studies from logs/
    python analysis.py --output figures/  # save plots to a custom dir

Produces:
    1. Console summary table: best hyperparameters per problem, grouped by PDE type
    2. figures/importance_<problem>.png   — hyperparameter importance per problem
    3. figures/importance_by_type.png     — importance aggregated by PDE type
    4. figures/parallel_coords.png        — parallel coordinates across all trials
    5. figures/boxplots.png               — distribution of each HP per PDE type
    6. figures/best_comparison.png        — best L2 / MSE per problem (bar chart)
    7. analysis_results.csv               — all data in one table for thesis
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import optuna
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from problems import PROBLEM_REGISTRY

# ──────────────────────────────────────────────────────────────────────────────
#  Configuration
# ──────────────────────────────────────────────────────────────────────────────

# Map problem name → PDE type (for grouping in plots)
PROBLEM_TYPE: Dict[str, str] = {
    name: entry["type"] for name, entry in PROBLEM_REGISTRY.items()
}

TYPE_ORDER = ["elliptic", "parabolic", "hyperbolic"]
TYPE_COLORS = {
    "elliptic":   "#1D9E75",   # teal
    "parabolic":  "#BA7517",   # amber
    "hyperbolic": "#D85A30",   # coral
}

# Hyperparameters we want to compare (must match Optuna trial param names)
HP_NAMES = ["n_layers", "n_neurons", "activation", "optimizer", "epochs", "lr"]


# ──────────────────────────────────────────────────────────────────────────────
#  Data loading
# ──────────────────────────────────────────────────────────────────────────────

def load_study(problem_name: str, storage: str) -> Optional[optuna.Study]:
    # Ищем study в порядке приоритета: v3_generic → v3_specific → v2
    for version in ["v3_generic", "v3_specific", "v2"]:
        study_name = f"automl_pinn_{version}_{problem_name}"
        try:
            study = optuna.load_study(study_name=study_name, storage=storage)
            return study
        except Exception:
            continue
    print(f"  [WARN] Could not load any study for '{problem_name}'")
    return None


def collect_all_trials(log_root: str = "logs") -> pd.DataFrame:
    """
    Walk logs/<problem>/optuna.db for every registered problem,
    load all completed trials, and return a unified DataFrame.
    """
    records = []
    for problem_name, entry in PROBLEM_REGISTRY.items():
        db_path = os.path.join(log_root, problem_name, "optuna.db")
        if not os.path.exists(db_path):
            print(f"  [SKIP] No DB found for {problem_name} at {db_path}")
            continue

        storage = f"sqlite:///{db_path}"
        study = load_study(problem_name, storage)
        if study is None:
            continue

        completed = [t for t in study.trials
                     if t.state == optuna.trial.TrialState.COMPLETE]
        print(f"  Loaded {len(completed):3d} completed trials for {problem_name}")

        for t in completed:
            row = {
                "problem":  problem_name,
                "pde_type": entry["type"],
                "trial":    t.number,
                "value":    t.value,   # relative L2 or residual MSE
            }
            row.update(t.params)
            records.append(row)

    if not records:
        raise RuntimeError("No trials found. Have you run automl_pinn.py for at least one problem?")

    df = pd.DataFrame(records)
    # Convert activation/optimizer to category for easier grouping
    for col in ["activation", "optimizer"]:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


# ──────────────────────────────────────────────────────────────────────────────
#  Console summary
# ──────────────────────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("  BEST HYPERPARAMETERS BY PROBLEM  (sorted by PDE type)")
    print("=" * 70)

    for pde_type in TYPE_ORDER:
        subset = df[df["pde_type"] == pde_type]
        if subset.empty:
            continue
        print(f"\n  ── {pde_type.upper()} ──")
        for problem in subset["problem"].unique():
            ps = subset[subset["problem"] == problem]
            best = ps.loc[ps["value"].idxmin()]
            print(f"    {problem:<12}  value={best['value']:.4e}", end="")
            for hp in HP_NAMES:
                if hp in best.index:
                    v = best[hp]
                    if isinstance(v, float):
                        print(f"  {hp}={v:.3g}", end="")
                    else:
                        print(f"  {hp}={v}", end="")
            print()
    print("=" * 70 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
#  Figure helpers
# ──────────────────────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ──────────────────────────────────────────────────────────────────────────────
#  Plot 1: Best metric per problem (bar chart)
# ──────────────────────────────────────────────────────────────────────────────

def plot_best_values(df: pd.DataFrame, out_dir: str) -> None:
    best = df.groupby("problem")["value"].min().reset_index()
    best["pde_type"] = best["problem"].map(PROBLEM_TYPE)
    best = best.sort_values(["pde_type", "problem"])

    fig, ax = plt.subplots(figsize=(9, 4))
    colors = [TYPE_COLORS[PROBLEM_TYPE[p]] for p in best["problem"]]
    bars = ax.bar(best["problem"], best["value"], color=colors, width=0.6, edgecolor="white")
    ax.set_yscale("log")
    ax.set_ylabel("Best metric (rel. L2 or residual MSE)", fontsize=11)
    ax.set_title("Best validation metric per problem", fontsize=12)
    ax.yaxis.set_major_formatter(mticker.LogFormatterSciNotation())

    # Legend for PDE types
    from matplotlib.patches import Patch
    handles = [Patch(color=TYPE_COLORS[t], label=t) for t in TYPE_ORDER if t in best["pde_type"].values]
    ax.legend(handles=handles, title="PDE type", fontsize=9)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    _save(fig, os.path.join(out_dir, "best_comparison.png"))


# ──────────────────────────────────────────────────────────────────────────────
#  Plot 2: Box plots of numeric HPs per PDE type
# ──────────────────────────────────────────────────────────────────────────────

def plot_boxplots(df: pd.DataFrame, out_dir: str) -> None:
    numeric_hps = [hp for hp in ["n_layers", "n_neurons", "epochs", "lr"]
                   if hp in df.columns]
    if not numeric_hps:
        return

    # Use only top-20% of trials per problem to show "good" configs
    def top20(g):
        q = g["value"].quantile(0.20)
        return g[g["value"] <= q]

    df_top = df.groupby("problem", group_keys=False).apply(top20, include_groups=False)

    n_hp = len(numeric_hps)
    fig, axes = plt.subplots(1, n_hp, figsize=(4 * n_hp, 4))
    if n_hp == 1:
        axes = [axes]

    for ax, hp in zip(axes, numeric_hps):
        data_by_type = [
            df_top[df_top["pde_type"] == t][hp].dropna().values
            for t in TYPE_ORDER
        ]
        bp = ax.boxplot(data_by_type, tick_labels=TYPE_ORDER, patch_artist=True,
                        medianprops=dict(color="black", linewidth=1.5))
        for patch, t in zip(bp["boxes"], TYPE_ORDER):
            patch.set_facecolor(TYPE_COLORS[t])
            patch.set_alpha(0.7)
        ax.set_title(hp, fontsize=11)
        if hp == "lr":
            ax.set_yscale("log")
        ax.tick_params(axis="x", rotation=15)

    fig.suptitle("HP distributions for top-20% trials — by PDE type", fontsize=12, y=1.02)
    fig.tight_layout()
    _save(fig, os.path.join(out_dir, "boxplots.png"))


# ──────────────────────────────────────────────────────────────────────────────
#  Plot 3: Activation frequency per PDE type
# ──────────────────────────────────────────────────────────────────────────────

def plot_activation_frequency(df: pd.DataFrame, out_dir: str) -> None:
    if "activation" not in df.columns:
        return

    def top20(g):
        q = g["value"].quantile(0.20)
        return g[g["value"] <= q]

    df_top = df.groupby("problem", group_keys=False).apply(top20, include_groups=False)
    acts = df_top["activation"].unique()

    fig, axes = plt.subplots(1, len(TYPE_ORDER), figsize=(4 * len(TYPE_ORDER), 3.5),
                             sharey=False)
    for ax, pde_type in zip(axes, TYPE_ORDER):
        subset = df_top[df_top["pde_type"] == pde_type]
        if subset.empty:
            ax.set_title(pde_type)
            continue
        counts = subset["activation"].value_counts()
        ax.bar(counts.index, counts.values, color=TYPE_COLORS[pde_type], alpha=0.8, edgecolor="white")
        ax.set_title(pde_type, fontsize=11)
        ax.set_ylabel("Count (top-20% trials)" if ax == axes[0] else "")

    fig.suptitle("Preferred activation functions — by PDE type", fontsize=12, y=1.02)
    fig.tight_layout()
    _save(fig, os.path.join(out_dir, "activation_frequency.png"))


# ──────────────────────────────────────────────────────────────────────────────
#  Plot 4: Hyperparameter importance (Optuna FanovaImportanceEvaluator)
# ──────────────────────────────────────────────────────────────────────────────

def plot_importance_by_type(log_root: str, out_dir: str) -> None:
    """Compute and plot mean HP importance per PDE type."""
    from optuna.importance import get_param_importances
    from optuna.importance import FanovaImportanceEvaluator

    evaluator = FanovaImportanceEvaluator(seed=42)
    type_importances: Dict[str, Dict[str, List[float]]] = {t: {} for t in TYPE_ORDER}

    for problem_name, entry in PROBLEM_REGISTRY.items():
        db_path = os.path.join(log_root, problem_name, "optuna.db")
        if not os.path.exists(db_path):
            continue
        try:
            study = optuna.load_study(
                study_name=f"automl_pinn_v3_generic_{problem_name}",
                storage=f"sqlite:///{db_path}",
            )
            imp = get_param_importances(study, evaluator=evaluator)
            pde_type = entry["type"]
            for hp, score in imp.items():
                type_importances[pde_type].setdefault(hp, []).append(score)
        except Exception as e:
            print(f"  [WARN] Importance failed for {problem_name}: {e}")

    # Aggregate (mean) and plot
    fig, axes = plt.subplots(1, len(TYPE_ORDER), figsize=(5 * len(TYPE_ORDER), 4), sharey=False)
    for ax, pde_type in zip(axes, TYPE_ORDER):
        agg = {hp: np.mean(scores)
               for hp, scores in type_importances[pde_type].items()
               if scores}
        if not agg:
            ax.set_title(pde_type)
            continue
        sorted_hp = sorted(agg, key=agg.get, reverse=True)
        ax.barh(sorted_hp[::-1], [agg[h] for h in sorted_hp[::-1]],
                color=TYPE_COLORS[pde_type], alpha=0.85, edgecolor="white")
        ax.set_title(pde_type, fontsize=11)
        ax.set_xlabel("Mean FANOVA importance" if ax == axes[-1] else "")
        ax.set_xlim(0, 1)

    fig.suptitle("Hyperparameter importance by PDE type (FANOVA)", fontsize=12, y=1.02)
    fig.tight_layout()
    _save(fig, os.path.join(out_dir, "importance_by_type.png"))


# ──────────────────────────────────────────────────────────────────────────────
#  Export CSV
# ──────────────────────────────────────────────────────────────────────────────

def export_csv(df: pd.DataFrame, out_dir: str) -> None:
    path = os.path.join(out_dir, "analysis_results.csv")
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")


# ──────────────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-PDE hyperparameter analysis")
    parser.add_argument("--log_root", type=str, default="logs")
    parser.add_argument("--output",   type=str, default="figures")
    args = parser.parse_args()

    print("\nLoading Optuna studies...")
    df = collect_all_trials(log_root=args.log_root)
    print(f"  Total trials loaded: {len(df)}")

    print_summary(df)

    print("Generating figures...")
    plot_best_values(df, args.output)
    plot_boxplots(df, args.output)
    plot_activation_frequency(df, args.output)
    plot_importance_by_type(args.log_root, args.output)
    export_csv(df, args.output)

    print("\nDone! All figures saved to:", args.output)


if __name__ == "__main__":
    main()