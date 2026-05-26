"""
reference_solutions.py
======================
Численные эталонные решения для задач без замкнутой аналитической формулы.
Запускается один раз перед экспериментами, результаты кешируются на диск.

Burgers:    преобразование Коула-Хопфа + квадратура Гаусса-Эрмита
Allen-Cahn: метод прямых (FD) + неявный решатель Radau (scipy)

Usage:
    python reference_solutions.py           # сгенерировать оба файла
    python reference_solutions.py --plot    # + сохранить PNG графики
"""

from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator


REF_DIR = "refs"


# ──────────────────────────────────────────────────────────────────────────────
#  Burgers
# ──────────────────────────────────────────────────────────────────────────────

def _burgers_u(x_arr: np.ndarray, t_arr: np.ndarray,
               nu: float, n_quad: int) -> np.ndarray:
    """
    Точное решение уравнения Бюргерса через преобразование Коула-Хопфа.

    НУ: u(x,0) = -sin(pi*x)  =>  F(x) = integral_0^x u0(s) ds
                                        = (cos(pi*x) - 1) / pi

    Преобразование: phi(x,t) = exp(-F(x)/(2*nu))
    Phi удовлетворяет уравнению теплопроводности:
        phi_t = nu * phi_xx

    Решение: phi(x,t) = 1/(2*sqrt(pi*nu*t)) *
                         integral phi(xi,0) * exp(-(x-xi)^2/(4*nu*t)) dxi

    Восстановление u:
        u(x,t) = -2*nu * (d/dx) ln(phi)
               = integral (x-xi)/t * phi(xi,0) * K(x,xi,t) dxi
                 / integral phi(xi,0) * K(x,xi,t) dxi

    где K(x,xi,t) = exp(-(x-xi)^2/(4*nu*t))  (ядро теплопроводности).

    Замена переменной xi = x + sqrt(4*nu*t)*s сводит интегрирование
    по (-inf, +inf) к стандартному виду для квадратуры Гаусса-Эрмита:
        integral f(s) exp(-s^2) ds ~ sum w_k * f(s_k)
    """
    nodes, weights = np.polynomial.hermite.hermgauss(n_quad)

    nx, nt = len(x_arr), len(t_arr)
    u = np.zeros((nx, nt))

    for j, t in enumerate(t_arr):
        if t == 0.0:
            u[:, j] = -np.sin(math.pi * x_arr)
            continue

        sigma = math.sqrt(4.0 * nu * t)   # ширина ядра

        for i, x in enumerate(x_arr):
            # xi = x + sigma * s  (замена переменной)
            xi = x + sigma * nodes          # (n_quad,)

            # phi(xi, 0) = exp(-F(xi) / (2*nu))
            # F(xi) = (cos(pi*xi) - 1) / pi
            F_xi = (np.cos(math.pi * xi) - 1.0) / math.pi
            phi0 = np.exp(-F_xi / (2.0 * nu))

            # (x - xi) / t = -sigma * s / t
            drift = -sigma * nodes / t      # (n_quad,)

            num = np.dot(weights, drift * phi0)
            den = np.dot(weights, phi0)

            u[i, j] = num / (den + 1e-300)

    return u


def make_burgers_reference(
    nx: int = 256,
    nt: int = 101,
    nu: float = 0.01 / math.pi,
    n_quad: int = 200,
    out_path: str = os.path.join(REF_DIR, "burgers_reference.pt"),
) -> dict:
    print("Burgers: вычисляю эталон (Коул-Хопф + квадратура)...")
    x = np.linspace(-1.0, 1.0, nx)
    t = np.linspace(0.0,  1.0, nt)
    u = _burgers_u(x, t, nu=nu, n_quad=n_quad)

    data = {
        "x":  torch.tensor(x, dtype=torch.float32),
        "t":  torch.tensor(t, dtype=torch.float32),
        "u":  torch.tensor(u, dtype=torch.float32),   # (nx, nt)
        "nu": nu,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(data, out_path)
    print(f"  Сохранено: {out_path}  shape={u.shape}  "
          f"max|u|={np.abs(u).max():.4f}  min={u.min():.4f}")
    return data


# ──────────────────────────────────────────────────────────────────────────────
#  Allen-Cahn
# ──────────────────────────────────────────────────────────────────────────────

def make_allen_cahn_reference(
    nx: int = 512,
    nt: int = 101,
    eps: float = 0.01,
    out_path: str = os.path.join(REF_DIR, "allen_cahn_reference.pt"),
) -> dict:
    """
    Метод прямых: конечные разности по x, интегрирование по t методом Radau.
    Radau — неявный метод, хорошо справляется с жёсткими задачами (eps = 0.01
    создаёт резкий фронт и делает систему жёсткой).

    ГУ: u(-1,t) = u(1,t) = -1  (заданы как фиксированные граничные узлы)
    НУ: u(x,0) = x^2 * cos(pi*x)
    """
    print("Allen-Cahn: вычисляю эталон (МПС + Radau, ~30 сек)...")
    x  = np.linspace(-1.0, 1.0, nx)
    dx = x[1] - x[0]
    t_eval = np.linspace(0.0, 1.0, nt)

    u0 = x ** 2 * np.cos(math.pi * x)
    u0[0]  = -1.0
    u0[-1] = -1.0

    def rhs(t: float, u: np.ndarray) -> np.ndarray:
        dudt = np.zeros_like(u)
        u_xx = (u[:-2] - 2.0 * u[1:-1] + u[2:]) / dx ** 2
        dudt[1:-1] = eps ** 2 * u_xx + u[1:-1] - u[1:-1] ** 3
        # граничные узлы фиксированы
        dudt[0]  = 0.0
        dudt[-1] = 0.0
        return dudt

    sol = solve_ivp(
        rhs, (0.0, 1.0), u0,
        method="Radau",
        t_eval=t_eval,
        rtol=1e-6,
        atol=1e-8,
    )

    if not sol.success:
        raise RuntimeError(f"solve_ivp не сошлось: {sol.message}")

    u = sol.y   # (nx, nt)

    data = {
        "x":   torch.tensor(x,      dtype=torch.float32),
        "t":   torch.tensor(t_eval, dtype=torch.float32),
        "u":   torch.tensor(u,      dtype=torch.float32),   # (nx, nt)
        "eps": eps,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(data, out_path)
    print(f"  Сохранено: {out_path}  shape={u.shape}  "
          f"max|u|={np.abs(u).max():.4f}  min={u.min():.4f}")
    return data


# ──────────────────────────────────────────────────────────────────────────────
#  Интерполяция — вызывается из objective.py при валидации
# ──────────────────────────────────────────────────────────────────────────────

def load_reference(path: str) -> dict:
    """Загрузить сохранённый эталон."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Эталон не найден: {path}\n"
            f"Запустите: python reference_solutions.py"
        )
    return torch.load(path, weights_only=False)


def interpolate_reference(
    data: dict,
    x_query: torch.Tensor,   # (n, 1)
    t_query: torch.Tensor,   # (n, 1)
) -> torch.Tensor:
    """
    Билинейная интерполяция предвычисленного эталона в произвольных точках.
    Возвращает тензор формы (n, 1).
    """
    x_np = data["x"].numpy()
    t_np = data["t"].numpy()
    u_np = data["u"].numpy()   # (nx, nt)

    interp = RegularGridInterpolator(
        (x_np, t_np), u_np,
        method="linear",
        bounds_error=False,
        fill_value=None,
    )

    pts = np.column_stack([
        x_query.detach().cpu().numpy().ravel(),
        t_query.detach().cpu().numpy().ravel(),
    ])   # (n, 2)

    u_vals = interp(pts)
    return torch.tensor(u_vals, dtype=torch.float32).unsqueeze(1)


# ──────────────────────────────────────────────────────────────────────────────
#  Опциональные графики
# ──────────────────────────────────────────────────────────────────────────────

def _plot(data: dict, title: str, fname: str) -> None:
    import matplotlib.pyplot as plt
    x = data["x"].numpy()
    t = data["t"].numpy()
    u = data["u"].numpy()
    T, X = np.meshgrid(t, x)
    fig, ax = plt.subplots(figsize=(7, 4))
    cm = ax.pcolormesh(T, X, u, shading="auto", cmap="RdBu_r")
    fig.colorbar(cm, ax=ax, label="u(x,t)")
    ax.set_xlabel("t")
    ax.set_ylabel("x")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    plt.close(fig)
    print(f"  График: {fname}")


# ──────────────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true",
                        help="Сохранить PNG-графики решений")
    args = parser.parse_args()

    d_burgers    = make_burgers_reference()
    d_allen_cahn = make_allen_cahn_reference()

    if args.plot:
        _plot(d_burgers,    "Burgers — эталон (Коул-Хопф)", "burgers_ref.png")
        _plot(d_allen_cahn, "Allen-Cahn — эталон (Radau)",  "allen_cahn_ref.png")

    print("\nГотово. Для использования в objective.py:")
    print("  from reference_solutions import load_reference, interpolate_reference")
    print("  data = load_reference('refs/burgers_reference.pt')")
    print("  u_ref = interpolate_reference(data, x_query, t_query)")