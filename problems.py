"""
PDE Problem definitions for AutoML PINN
========================================
Changes from original:
  - Added exact_solution() static methods to problems with known analytical solutions.
    These are consumed by objective.py to compute true relative L2 error.
  - Signature: exact_solution(coords: Dict[str, Tensor], **kwargs) -> Tensor (n, 1)
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
from pina import LabelTensor
from pina.condition import Condition
from pina.domain import CartesianDomain
from pina.equation import Equation
from pina.problem import SpatialProblem, TimeDependentProblem


# ══════════════════════════════════════════════════════════════════════════════
#  ELLIPTIC PROBLEMS
# ══════════════════════════════════════════════════════════════════════════════


class PoissonProblem(SpatialProblem):
    """
    Poisson's equation (2D):
        -u_xx - u_yy = f(x,y),   (x,y) in [0,1]^2
    Exact solution: u = sin(pi*x) * sin(pi*y)
    """

    output_variables = ["u"]
    spatial_domain = CartesianDomain({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    input_labels: List[str] = ["x", "y"]
    domain_ranges: List[Tuple[float, float]] = [(0.0, 1.0), (0.0, 1.0)]

    def __init__(self):
        self._conditions = {
            "pde": Condition(
                domain=CartesianDomain({"x": [0.0, 1.0], "y": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: self.pde_residual(inp, out)),
            ),
            "bc_bottom": Condition(
                domain=CartesianDomain({"x": [0.0, 1.0], "y": 0.0}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
            "bc_top": Condition(
                domain=CartesianDomain({"x": [0.0, 1.0], "y": 1.0}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
            "bc_left": Condition(
                domain=CartesianDomain({"x": 0.0, "y": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
            "bc_right": Condition(
                domain=CartesianDomain({"x": 1.0, "y": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
        }
        super().__init__()

    @property
    def conditions(self):
        return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_x = grad[:, [0]]
        u_y = grad[:, [1]]
        u_xx = torch.autograd.grad(u_x.sum(), input_, create_graph=True)[0][:, [0]]
        u_yy = torch.autograd.grad(u_y.sum(), input_, create_graph=True)[0][:, [1]]
        x = input_.extract(["x"])
        y = input_.extract(["y"])
        f = 2.0 * math.pi ** 2 * torch.sin(math.pi * x) * torch.sin(math.pi * y)
        return -u_xx - u_yy - f

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        """u(x,y) = sin(pi*x) * sin(pi*y)"""
        return torch.sin(math.pi * coords["x"]) * torch.sin(math.pi * coords["y"])


class LaplaceProblem(SpatialProblem):
    """
    Laplace's equation (2D):
        u_xx + u_yy = 0,   (x,y) in [0,1]^2
    Exact: u = sin(pi*x) * sinh(pi*y) / sinh(pi)
    """

    output_variables = ["u"]
    spatial_domain = CartesianDomain({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    input_labels: List[str] = ["x", "y"]
    domain_ranges: List[Tuple[float, float]] = [(0.0, 1.0), (0.0, 1.0)]

    def __init__(self):
        self._conditions = {
            "pde": Condition(
                domain=CartesianDomain({"x": [0.0, 1.0], "y": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: self.pde_residual(inp, out)),
            ),
            "bc_bottom": Condition(
                domain=CartesianDomain({"x": [0.0, 1.0], "y": 0.0}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
            "bc_top": Condition(
                domain=CartesianDomain({"x": [0.0, 1.0], "y": 1.0}),
                equation=Equation(lambda inp, out: self.bc_top(inp, out)),
            ),
            "bc_left": Condition(
                domain=CartesianDomain({"x": 0.0, "y": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
            "bc_right": Condition(
                domain=CartesianDomain({"x": 1.0, "y": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
        }
        super().__init__()

    @property
    def conditions(self):
        return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_x = grad[:, [0]]
        u_y = grad[:, [1]]
        u_xx = torch.autograd.grad(u_x.sum(), input_, create_graph=True)[0][:, [0]]
        u_yy = torch.autograd.grad(u_y.sum(), input_, create_graph=True)[0][:, [1]]
        return u_xx + u_yy

    def bc_top(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u_pred = output_.extract(["u"])
        x = input_.extract(["x"])
        return u_pred - torch.sin(math.pi * x)

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        """u(x,y) = sin(pi*x) * sinh(pi*y) / sinh(pi)"""
        return (torch.sin(math.pi * coords["x"])
                * torch.sinh(math.pi * coords["y"])
                / math.sinh(math.pi))


# ══════════════════════════════════════════════════════════════════════════════
#  PARABOLIC PROBLEMS
# ══════════════════════════════════════════════════════════════════════════════


class BurgersProblem(TimeDependentProblem, SpatialProblem):
    """
    Burgers' equation:
        u_t + u * u_x = nu * u_xx,   x in [-1, 1],  t in [0, 1]
    IC: u(x, 0) = -sin(pi*x)
    No simple closed-form exact solution — residual MSE used as proxy.
    """

    output_variables = ["u"]
    spatial_domain   = CartesianDomain({"x": [-1.0, 1.0]})
    temporal_domain  = CartesianDomain({"t": [0.0, 1.0]})
    input_labels     = ["x", "t"]
    domain_ranges    = [(-1.0, 1.0), (0.0, 1.0)]

    def __init__(self, nu: float = 0.01 / math.pi):
        self._conditions = {
            "pde": Condition(
                domain=CartesianDomain({"x": [-1.0, 1.0], "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: self.pde_residual(inp, out)),
            ),
            "ic": Condition(
                domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                equation=Equation(lambda inp, out: self.initial_condition(inp, out)),
            ),
            "bc_left": Condition(
                domain=CartesianDomain({"x": -1.0, "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
            "bc_right": Condition(
                domain=CartesianDomain({"x": 1.0, "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
        }
        super().__init__()
        self.nu = nu

    @property
    def conditions(self):
        return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u    = output_.extract(["u"])
        u_t  = torch.autograd.grad(u.sum(), input_, create_graph=True)[0][:, [1]]
        u_x  = torch.autograd.grad(u.sum(), input_, create_graph=True)[0][:, [0]]
        u_xx = torch.autograd.grad(u_x.sum(), input_, create_graph=True)[0][:, [0]]
        return u_t + u * u_x - self.nu * u_xx

    def initial_condition(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u_pred = output_.extract(["u"])
        x      = input_.extract(["x"])
        return u_pred - (-torch.sin(math.pi * x))

    # No exact_solution — objective will fall back to residual MSE


class HeatProblem(TimeDependentProblem, SpatialProblem):
    """
    Heat equation:
        u_t = alpha * u_xx,   x in [0, 1],  t in [0, 1]
    IC: u(x, 0) = sin(pi*x)
    BC: u(0,t) = u(1,t) = 0
    Exact: u = sin(pi*x) * exp(-alpha * pi^2 * t)
    """

    output_variables = ["u"]
    spatial_domain   = CartesianDomain({"x": [0.0, 1.0]})
    temporal_domain  = CartesianDomain({"t": [0.0, 1.0]})
    input_labels: List[str]             = ["x", "t"]
    domain_ranges: List[Tuple[float, float]] = [(0.0, 1.0), (0.0, 1.0)]

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self._conditions = {
            "pde": Condition(
                domain=CartesianDomain({"x": [0.0, 1.0], "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: self.pde_residual(inp, out)),
            ),
            "ic": Condition(
                domain=CartesianDomain({"x": [0.0, 1.0], "t": 0.0}),
                equation=Equation(lambda inp, out: self.initial_condition(inp, out)),
            ),
            "bc_left": Condition(
                domain=CartesianDomain({"x": 0.0, "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
            "bc_right": Condition(
                domain=CartesianDomain({"x": 1.0, "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
        }
        super().__init__()

    @property
    def conditions(self):
        return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u    = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_t  = grad[:, [1]]
        u_x  = grad[:, [0]]
        u_xx = torch.autograd.grad(u_x.sum(), input_, create_graph=True)[0][:, [0]]
        return u_t - self.alpha * u_xx

    def initial_condition(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u_pred = output_.extract(["u"])
        x = input_.extract(["x"])
        return u_pred - torch.sin(math.pi * x)

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], alpha: float = 0.05, **kwargs) -> torch.Tensor:
        """u(x,t) = sin(pi*x) * exp(-alpha * pi^2 * t)"""
        return (torch.sin(math.pi * coords["x"])
                * torch.exp(-alpha * math.pi ** 2 * coords["t"]))


class AllenCahnProblem(TimeDependentProblem, SpatialProblem):
    """
    Allen-Cahn equation:
        u_t = eps^2 * u_xx + u - u^3,   x in [-1,1],  t in [0,1]
    IC: u(x,0) = x^2 * cos(pi*x)
    BC: u(-1,t) = u(1,t) = -1
    No simple closed-form — residual MSE used as proxy.
    """

    output_variables = ["u"]
    spatial_domain = CartesianDomain({"x": [-1.0, 1.0]})
    temporal_domain = CartesianDomain({"t": [0.0, 1.0]})
    input_labels: List[str] = ["x", "t"]
    domain_ranges: List[Tuple[float, float]] = [(-1.0, 1.0), (0.0, 1.0)]

    def __init__(self, eps: float = 0.01):
        self.eps = eps
        self._conditions = {
            "pde": Condition(
                domain=CartesianDomain({"x": [-1.0, 1.0], "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: self.pde_residual(inp, out)),
            ),
            "ic": Condition(
                domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                equation=Equation(lambda inp, out: self.initial_condition(inp, out)),
            ),
            "bc_left": Condition(
                domain=CartesianDomain({"x": -1.0, "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: out.extract(["u"]) + 1.0),
            ),
            "bc_right": Condition(
                domain=CartesianDomain({"x": 1.0, "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: out.extract(["u"]) + 1.0),
            ),
        }
        super().__init__()

    @property
    def conditions(self):
        return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_t = grad[:, [1]]
        u_x = grad[:, [0]]
        u_xx = torch.autograd.grad(u_x.sum(), input_, create_graph=True)[0][:, [0]]
        return u_t - self.eps ** 2 * u_xx - u + u ** 3

    def initial_condition(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u_pred = output_.extract(["u"])
        x = input_.extract(["x"])
        return u_pred - x ** 2 * torch.cos(math.pi * x)

    # No exact_solution


# ══════════════════════════════════════════════════════════════════════════════
#  HYPERBOLIC PROBLEMS
# ══════════════════════════════════════════════════════════════════════════════


class WaveProblem(TimeDependentProblem, SpatialProblem):
    """
    Wave equation:
        u_tt = c^2 * u_xx,   x in [-1,1],  t in [0,1]
    IC: u(x,0) = sin(pi*x),  u_t(x,0) = 0
    Exact: u = sin(pi*x) * cos(c*pi*t)
    """

    output_variables = ["u"]
    spatial_domain = CartesianDomain({"x": [-1.0, 1.0]})
    temporal_domain = CartesianDomain({"t": [0.0, 1.0]})
    input_labels: List[str] = ["x", "t"]
    domain_ranges: List[Tuple[float, float]] = [(-1.0, 1.0), (0.0, 1.0)]

    def __init__(self, c: float = 1.0):
        self.c = c
        self._conditions = {
            "pde": Condition(
                domain=CartesianDomain({"x": [-1.0, 1.0], "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: self.pde_residual(inp, out)),
            ),
            "ic_u": Condition(
                domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                equation=Equation(lambda inp, out: self.ic_displacement(inp, out)),
            ),
            "ic_ut": Condition(
                domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                equation=Equation(lambda inp, out: self.ic_velocity(inp, out)),
            ),
            "bc_left": Condition(
                domain=CartesianDomain({"x": -1.0, "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
            "bc_right": Condition(
                domain=CartesianDomain({"x": 1.0, "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: out.extract(["u"])),
            ),
        }
        super().__init__()

    @property
    def conditions(self):
        return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_t = grad[:, [1]]
        u_x = grad[:, [0]]
        u_tt = torch.autograd.grad(u_t.sum(), input_, create_graph=True)[0][:, [1]]
        u_xx = torch.autograd.grad(u_x.sum(), input_, create_graph=True)[0][:, [0]]
        return u_tt - self.c ** 2 * u_xx

    def ic_displacement(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u_pred = output_.extract(["u"])
        x = input_.extract(["x"])
        return u_pred - torch.sin(math.pi * x)

    def ic_velocity(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u = output_.extract(["u"])
        u_t = torch.autograd.grad(u.sum(), input_, create_graph=True)[0][:, [1]]
        return u_t

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], c: float = 1.0, **kwargs) -> torch.Tensor:
        """u(x,t) = sin(pi*x) * cos(c*pi*t)"""
        return torch.sin(math.pi * coords["x"]) * torch.cos(c * math.pi * coords["t"])


class AdvectionProblem(TimeDependentProblem, SpatialProblem):
    """
    Advection (transport) equation:
        u_t + c * u_x = 0,   x in [-1,1],  t in [0,1]
    Exact: u = sin(pi*(x - c*t))
    """

    output_variables = ["u"]
    spatial_domain = CartesianDomain({"x": [-1.0, 1.0]})
    temporal_domain = CartesianDomain({"t": [0.0, 1.0]})
    input_labels: List[str] = ["x", "t"]
    domain_ranges: List[Tuple[float, float]] = [(-1.0, 1.0), (0.0, 1.0)]

    def __init__(self, c: float = 1.0):
        self.c = c
        self._conditions = {
            "pde": Condition(
                domain=CartesianDomain({"x": [-1.0, 1.0], "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: self.pde_residual(inp, out)),
            ),
            "ic": Condition(
                domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                equation=Equation(lambda inp, out: self.initial_condition(inp, out)),
            ),
            "bc_left": Condition(
                domain=CartesianDomain({"x": -1.0, "t": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: self.bc_inflow(inp, out)),
            ),
        }
        super().__init__()

    @property
    def conditions(self):
        return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_t = grad[:, [1]]
        u_x = grad[:, [0]]
        return u_t + self.c * u_x

    def initial_condition(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u_pred = output_.extract(["u"])
        x = input_.extract(["x"])
        return u_pred - torch.sin(math.pi * x)

    def bc_inflow(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u_pred = output_.extract(["u"])
        t = input_.extract(["t"])
        u_exact = -torch.sin(math.pi * self.c * t)
        return u_pred - u_exact

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], c: float = 1.0, **kwargs) -> torch.Tensor:
        """u(x,t) = sin(pi*(x - c*t))"""
        return torch.sin(math.pi * (coords["x"] - c * coords["t"]))


# ══════════════════════════════════════════════════════════════════════════════
#  REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

PROBLEM_REGISTRY = {
    # Elliptic  — have exact solution
    "poisson":    {"cls": PoissonProblem,    "kwargs": {},                     "type": "elliptic"},
    "laplace":    {"cls": LaplaceProblem,    "kwargs": {},                     "type": "elliptic"},
    # Parabolic — heat has exact solution; burgers and allen_cahn use residual
    "burgers":    {"cls": BurgersProblem,    "kwargs": {"nu": 0.01/math.pi},   "type": "parabolic"},
    "heat":       {"cls": HeatProblem,       "kwargs": {"alpha": 0.05},        "type": "parabolic"},
    "allen_cahn": {"cls": AllenCahnProblem,  "kwargs": {"eps": 0.01},          "type": "parabolic"},
    # Hyperbolic — both have exact solutions
    "wave":       {"cls": WaveProblem,       "kwargs": {"c": 1.0},             "type": "hyperbolic"},
    "advection":  {"cls": AdvectionProblem,  "kwargs": {"c": 1.0},             "type": "hyperbolic"},
}