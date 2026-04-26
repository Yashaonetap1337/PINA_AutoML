"""
plot_best.py  —  визуализация лучшего PINN-решения vs аналитического
=====================================================================
Загружает best_params.json, переобучает модель с лучшими параметрами,
строит совместный график PINN vs точного решения.

Usage:
    python plot_best.py --problem heat
    python plot_best.py --problem wave --output figures/
    python plot_best.py --problem poisson --nx 100 --nt 100
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pina import LabelTensor, Trainer
from pina.solver import PINN
from pina.optim import TorchOptimizer, TorchScheduler

from model import SearchSpace, build_model, FourierFeedForward, ACTIVATION_MAP
from problems import PROBLEM_REGISTRY
from pina.model import FeedForward

# ──────────────────────────────────────────────────────────────────────────────
#  Очистка distributed env vars
# ──────────────────────────────────────────────────────────────────────────────
for _var in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "NODE_RANK",
             "SLURM_NTASKS", "SLURM_PROCID", "SLURM_LOCALID",
             "SLURM_NODEID", "TORCHELASTIC_RESTART_COUNT",
             "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE"):
    os.environ.pop(_var, None)


# ──────────────────────────────────────────────────────────────────────────────
#  Загрузка параметров и переобучение
# ──────────────────────────────────────────────────────────────────────────────

def load_best_params(problem_name: str) -> dict:
    path = os.path.join("logs", problem_name, "best_params.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Не найден {path}. Запустите automl_pinn.py сначала.")
    with open(path) as f:
        data = json.load(f)
    print(f"  Лучший триал #{data['trial']}, value={data['value']:.4e}")
    for k, v in data["params"].items():
        print(f"    {k:<18} = {v}")
    return data["params"]


def retrain_best(problem_name: str, params: dict, n_colloc: int = 3000) -> torch.nn.Module:
    """Переобучает модель с лучшими параметрами и возвращает её."""
    entry    = PROBLEM_REGISTRY[problem_name]
    problem  = entry["cls"](**entry["kwargs"])
    problem.discretise_domain(n=n_colloc, mode=params.get("colloc_mode", "random"),
                              domains="all")

    input_labels = getattr(entry["cls"], "input_labels", ["x", "t"])
    input_dim    = len(input_labels)
    output_dim   = len(getattr(entry["cls"], "output_variables", ["u"]))

    # Собираем модель вручную из сохранённых параметров
    act_cls = ACTIVATION_MAP[params["activation"]]
    layers  = [params["n_neurons"]] * params["n_layers"]
    use_fourier = params.get("use_fourier", "no") == "yes"

    if use_fourier:
        model = FourierFeedForward(input_dim, output_dim, layers, act_cls, n_freq=3)
    else:
        model = FeedForward(input_dim, output_dim, layers=layers, func=act_cls)

    epochs   = params["epochs"]
    lr       = params["lr"]
    use_lbfgs    = params.get("use_lbfgs", "no") == "yes"
    changing_pt  = params.get("changing_point", 0.7)
    lbfgs_lr     = params.get("lbfgs_lr", 0.1)

    if use_lbfgs:
        adam_epochs  = max(1, int(epochs * changing_pt))
        lbfgs_epochs = max(1, epochs - adam_epochs)
    else:
        adam_epochs  = epochs
        lbfgs_epochs = 0

    # Фаза Adam
    opt_name = params.get("optimizer", "adam")
    opt_cls  = torch.optim.AdamW if opt_name == "adamw" else torch.optim.Adam
    optimizer = TorchOptimizer(opt_cls, lr=lr)
    scheduler = TorchScheduler(torch.optim.lr_scheduler.CosineAnnealingLR,
                               T_max=adam_epochs)
    pinn = PINN(problem=problem, model=model, optimizer=optimizer, scheduler=scheduler)

    trainer_kwargs = dict(
        enable_progress_bar=True,
        enable_model_summary=False,
        enable_checkpointing=False,
        logger=False,
        accelerator="gpu",
        devices=1,
    )

    print(f"\n  Обучение Adam: {adam_epochs} эпох...")
    Trainer(solver=pinn, max_epochs=adam_epochs, **trainer_kwargs).train()

    if use_lbfgs and lbfgs_epochs > 0:
        print(f"  Обучение L-BFGS: {lbfgs_epochs} эпох...")
        lbfgs_opt = TorchOptimizer(torch.optim.LBFGS, lr=lbfgs_lr,
                                   max_iter=20, history_size=50)
        pinn2 = PINN(problem=problem, model=model, optimizer=lbfgs_opt)
        Trainer(solver=pinn2, max_epochs=lbfgs_epochs, **trainer_kwargs).train()

    model.eval()
    return model


# ──────────────────────────────────────────────────────────────────────────────
#  Генерация сетки и предсказание
# ──────────────────────────────────────────────────────────────────────────────

def make_grid(domain_ranges, input_labels, nx, nt):
    """
    Возвращает meshgrid и LabelTensor для подачи в модель.
    Для 1D+t: x (nx,), t (nt,) → grid (nx*nt, 2)
    Для 2D:   x (nx,), y (nt,) → grid (nx*nt, 2)
    """
    axes = [np.linspace(lo, hi, nx if i == 0 else nt)
            for i, (lo, hi) in enumerate(domain_ranges)]
    grids = np.meshgrid(*axes, indexing="ij")   # каждый (nx, nt)
    flat  = [g.ravel() for g in grids]
    arr   = torch.tensor(np.stack(flat, axis=1), dtype=torch.float32)
    inp   = LabelTensor(arr, input_labels)
    return grids, inp


def predict(model, inp: LabelTensor) -> np.ndarray:
    with torch.no_grad():
        out = model(inp).cpu().numpy().reshape(-1)
    return out


# ──────────────────────────────────────────────────────────────────────────────
#  Построение графиков
# ──────────────────────────────────────────────────────────────────────────────

def plot_1d_time(problem_name, grids, u_pinn, u_exact, input_labels,
                 params, out_path, entry):
    """
    Для задач с x и t: heatmap (x vs t) + срезы по t.
    """
    X, T = grids   # (nx, nt)
    nx, nt = X.shape
    U_pinn  = u_pinn.reshape(nx, nt)
    U_exact = u_exact.reshape(nx, nt) if u_exact is not None else None

    n_cols = 3 if U_exact is not None else 2
    fig = plt.figure(figsize=(5 * n_cols, 10))
    gs  = gridspec.GridSpec(2, n_cols, hspace=0.4, wspace=0.35)

    vmin = U_exact.min() if U_exact is not None else U_pinn.min()
    vmax = U_exact.max() if U_exact is not None else U_pinn.max()
    kw   = dict(shading="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax)

    # Heatmap PINN
    ax = fig.add_subplot(gs[0, 0])
    c  = ax.pcolormesh(T, X, U_pinn, **kw)
    fig.colorbar(c, ax=ax)
    ax.set_title("PINN решение")
    ax.set_xlabel(input_labels[1]); ax.set_ylabel(input_labels[0])

    # Heatmap exact
    if U_exact is not None:
        ax2 = fig.add_subplot(gs[0, 1])
        c2  = ax2.pcolormesh(T, X, U_exact, **kw)
        fig.colorbar(c2, ax=ax2)
        ax2.set_title("Точное решение")
        ax2.set_xlabel(input_labels[1]); ax2.set_ylabel(input_labels[0])

        # Heatmap ошибки
        ax3 = fig.add_subplot(gs[0, 2])
        err = np.abs(U_pinn - U_exact)
        c3  = ax3.pcolormesh(T, X, err, shading="auto", cmap="hot_r")
        fig.colorbar(c3, ax=ax3)
        ax3.set_title(f"|PINN − exact|  (rel-L2={params.get('value','?'):.3e})")
        ax3.set_xlabel(input_labels[1]); ax3.set_ylabel(input_labels[0])

    # Срезы по времени
    ax_sl = fig.add_subplot(gs[1, :])
    t_arr = T[0, :]
    x_arr = X[:, 0]
    indices = np.linspace(0, nt - 1, min(5, nt), dtype=int)
    colors_sl = plt.cm.viridis(np.linspace(0, 1, len(indices)))

    for idx, color in zip(indices, colors_sl):
        t_val = t_arr[idx]
        ax_sl.plot(x_arr, U_pinn[:, idx], color=color,
                   linewidth=2, label=f"PINN t={t_val:.2f}")
        if U_exact is not None:
            ax_sl.plot(x_arr, U_exact[:, idx], color=color,
                       linewidth=1.5, linestyle="--", alpha=0.8)

    if U_exact is not None:
        ax_sl.plot([], [], "k-",  linewidth=2,   label="PINN")
        ax_sl.plot([], [], "k--", linewidth=1.5, label="Exact", alpha=0.8)
    ax_sl.set_xlabel(input_labels[0]); ax_sl.set_ylabel("u")
    ax_sl.set_title("Срезы по времени (сплошная — PINN, штрих — exact)")
    ax_sl.legend(fontsize=8, ncol=2)
    ax_sl.grid(True, alpha=0.3)

    _finalize(fig, problem_name, params, out_path)


def plot_2d(problem_name, grids, u_pinn, u_exact, input_labels,
            params, out_path, entry):
    """Для 2D задач (poisson, laplace): contour PINN vs exact."""
    X, Y = grids
    nx, ny = X.shape
    U_pinn  = u_pinn.reshape(nx, ny)
    U_exact = u_exact.reshape(nx, ny) if u_exact is not None else None

    n_cols = 3 if U_exact is not None else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4.5))
    if n_cols == 1:
        axes = [axes]

    vmin = U_exact.min() if U_exact is not None else U_pinn.min()
    vmax = U_exact.max() if U_exact is not None else U_pinn.max()
    kw   = dict(shading="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax)

    c = axes[0].pcolormesh(X, Y, U_pinn, **kw)
    fig.colorbar(c, ax=axes[0]); axes[0].set_title("PINN решение")
    axes[0].set_xlabel(input_labels[0]); axes[0].set_ylabel(input_labels[1])

    if U_exact is not None:
        c2 = axes[1].pcolormesh(X, Y, U_exact, **kw)
        fig.colorbar(c2, ax=axes[1]); axes[1].set_title("Точное решение")
        axes[1].set_xlabel(input_labels[0]); axes[1].set_ylabel(input_labels[1])

        err = np.abs(U_pinn - U_exact)
        c3  = axes[2].pcolormesh(X, Y, err, shading="auto", cmap="hot_r")
        fig.colorbar(c3, ax=axes[2])
        axes[2].set_title(f"|PINN − exact|  (rel-L2={params.get('value','?'):.3e})")
        axes[2].set_xlabel(input_labels[0]); axes[2].set_ylabel(input_labels[1])

    _finalize(fig, problem_name, params, out_path)


def _finalize(fig, problem_name, params, out_path):
    pde_type = PROBLEM_REGISTRY[problem_name]["type"]
    title = (f"{problem_name} ({pde_type})  |  "
             f"layers={params.get('n_layers')}  neurons={params.get('n_neurons')}  "
             f"act={params.get('activation')}  "
             f"L-BFGS={'yes' if params.get('use_lbfgs')=='yes' else 'no'}")
    fig.suptitle(title, fontsize=11, y=1.01)
    os.makedirs(out_path, exist_ok=True)
    fname = os.path.join(out_path, f"{problem_name}_best.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  График сохранён: {fname}")


# ──────────────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    available = list(PROBLEM_REGISTRY.keys())
    parser = argparse.ArgumentParser(description="Plot best PINN vs exact solution")
    parser.add_argument("--problem", required=True, choices=available)
    parser.add_argument("--output",  default="figures")
    parser.add_argument("--nx",      type=int, default=200,
                        help="Точек по первой оси (x или x для 2D)")
    parser.add_argument("--nt",      type=int, default=200,
                        help="Точек по второй оси (t или y для 2D)")
    parser.add_argument("--n_colloc",type=int, default=3000)
    args = parser.parse_args()

    entry        = PROBLEM_REGISTRY[args.problem]
    input_labels = getattr(entry["cls"], "input_labels", ["x", "t"])
    domain_ranges= getattr(entry["cls"], "domain_ranges", [(-1., 1.), (0., 1.)])
    exact_fn     = getattr(entry["cls"], "exact_solution", None)

    print(f"\n{'='*55}")
    print(f"  Задача: {args.problem}  ({entry['type']})")
    print(f"{'='*55}")

    # 1. Загрузка лучших параметров
    print("\n[1] Загрузка best_params.json...")
    params = load_best_params(args.problem)

    # Добавляем value для заголовка графика
    with open(os.path.join("logs", args.problem, "best_params.json")) as f:
        params["value"] = json.load(f)["value"]

    # 2. Переобучение
    print("\n[2] Переобучение с лучшими параметрами...")
    model = retrain_best(args.problem, params, n_colloc=args.n_colloc)

    # 3. Сетка предсказаний
    print("\n[3] Вычисление предсказаний на сетке...")
    grids, inp = make_grid(domain_ranges, input_labels, args.nx, args.nt)
    u_pinn = predict(model, inp)

    # 4. Точное решение
    u_exact = None
    if exact_fn is not None:
        coords = {lbl: torch.tensor(g.ravel()[:, None], dtype=torch.float32)
                  for lbl, g in zip(input_labels, grids)}
        with torch.no_grad():
            u_exact = exact_fn(coords, **entry["kwargs"]).numpy().ravel()
        rel_l2 = np.linalg.norm(u_pinn - u_exact) / (np.linalg.norm(u_exact) + 1e-10)
        print(f"  rel-L2 на сетке {args.nx}×{args.nt}: {rel_l2:.4e}")
    else:
        print("  Точное решение недоступно (Burgers/Allen-Cahn) — строим только PINN.")

    # 5. График
    print("\n[4] Построение графика...")
    is_2d = len(input_labels) == 2 and input_labels[1] in ("y",)

    if is_2d or "t" not in input_labels:
        plot_2d(args.problem, grids, u_pinn, u_exact,
                input_labels, params, args.output, entry)
    else:
        plot_1d_time(args.problem, grids, u_pinn, u_exact,
                     input_labels, params, args.output, entry)


if __name__ == "__main__":
    main()