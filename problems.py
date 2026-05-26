"""
PDE Problem definitions for AutoML PINN
========================================
Each problem class follows the PINA interface and provides:
  - output_variables, spatial_domain, temporal_domain (if applicable)
  - conditions dict with PDE residual + boundary/initial conditions
  - input_labels / domain_ranges class attributes for validation
  - exact_solution() static method where closed-form is available

Supported PDEs:
  Elliptic:   PoissonProblem, LaplaceProblem, HelmholtzProblem
  Parabolic:  BurgersProblem, HeatProblem, AllenCahnProblem, FisherKPPProblem
  Hyperbolic: WaveProblem, AdvectionProblem, KleinGordonProblem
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
    Source term:    f = 2*pi^2 * sin(pi*x) * sin(pi*y)
    Boundary:       u = 0 on all edges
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
            "bc_bottom": Condition(domain=CartesianDomain({"x": [0.0, 1.0], "y": 0.0}),
                                   equation=Equation(lambda inp, out: out.extract(["u"]))),
            "bc_top":    Condition(domain=CartesianDomain({"x": [0.0, 1.0], "y": 1.0}),
                                   equation=Equation(lambda inp, out: out.extract(["u"]))),
            "bc_left":   Condition(domain=CartesianDomain({"x": 0.0, "y": [0.0, 1.0]}),
                                   equation=Equation(lambda inp, out: out.extract(["u"]))),
            "bc_right":  Condition(domain=CartesianDomain({"x": 1.0, "y": [0.0, 1.0]}),
                                   equation=Equation(lambda inp, out: out.extract(["u"]))),
        }
        super().__init__()

    @property
    def conditions(self): return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_xx = torch.autograd.grad(grad[:, [0]].sum(), input_, create_graph=True)[0][:, [0]]
        u_yy = torch.autograd.grad(grad[:, [1]].sum(), input_, create_graph=True)[0][:, [1]]
        x, y = input_.extract(["x"]), input_.extract(["y"])
        f = 2.0 * math.pi ** 2 * torch.sin(math.pi * x) * torch.sin(math.pi * y)
        return -u_xx - u_yy - f

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        return torch.sin(math.pi * coords["x"]) * torch.sin(math.pi * coords["y"])


class LaplaceProblem(SpatialProblem):
    """
    Laplace's equation (2D):
        u_xx + u_yy = 0,   (x,y) in [0,1]^2
    BC: u(x,0)=0, u(x,1)=sin(pi*x), u(0,y)=0, u(1,y)=0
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
            "bc_bottom": Condition(domain=CartesianDomain({"x": [0.0, 1.0], "y": 0.0}),
                                   equation=Equation(lambda inp, out: out.extract(["u"]))),
            "bc_top":    Condition(domain=CartesianDomain({"x": [0.0, 1.0], "y": 1.0}),
                                   equation=Equation(lambda inp, out: self.bc_top(inp, out))),
            "bc_left":   Condition(domain=CartesianDomain({"x": 0.0, "y": [0.0, 1.0]}),
                                   equation=Equation(lambda inp, out: out.extract(["u"]))),
            "bc_right":  Condition(domain=CartesianDomain({"x": 1.0, "y": [0.0, 1.0]}),
                                   equation=Equation(lambda inp, out: out.extract(["u"]))),
        }
        super().__init__()

    @property
    def conditions(self): return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_xx = torch.autograd.grad(grad[:, [0]].sum(), input_, create_graph=True)[0][:, [0]]
        u_yy = torch.autograd.grad(grad[:, [1]].sum(), input_, create_graph=True)[0][:, [1]]
        return u_xx + u_yy

    def bc_top(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        return output_.extract(["u"]) - torch.sin(math.pi * input_.extract(["x"]))

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        return (torch.sin(math.pi * coords["x"])
                * torch.sinh(math.pi * coords["y"])
                / math.sinh(math.pi))


class HelmholtzProblem(SpatialProblem):
    """
    Helmholtz equation (2D):
        u_xx + u_yy + k^2 * u = f(x,y),   (x,y) in [0,1]^2

    Exact solution: u = sin(pi*x) * sin(pi*y)
    Source term:    f = (k^2 - 2*pi^2) * sin(pi*x) * sin(pi*y)
    Boundary:       u = 0 on all edges

    The reaction term k^2*u shifts the spectrum relative to Poisson.
    With k=1 the problem is subcritical (no resonance since k < pi*sqrt(2)).
    This tests whether PINN needs different architecture than pure Poisson.
    """
    output_variables = ["u"]
    spatial_domain = CartesianDomain({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    input_labels: List[str] = ["x", "y"]
    domain_ranges: List[Tuple[float, float]] = [(0.0, 1.0), (0.0, 1.0)]

    def __init__(self, k: float = 1.0):
        self.k = k
        self._conditions = {
            "pde": Condition(
                domain=CartesianDomain({"x": [0.0, 1.0], "y": [0.0, 1.0]}),
                equation=Equation(lambda inp, out: self.pde_residual(inp, out)),
            ),
            "bc_bottom": Condition(domain=CartesianDomain({"x": [0.0, 1.0], "y": 0.0}),
                                   equation=Equation(lambda inp, out: out.extract(["u"]))),
            "bc_top":    Condition(domain=CartesianDomain({"x": [0.0, 1.0], "y": 1.0}),
                                   equation=Equation(lambda inp, out: out.extract(["u"]))),
            "bc_left":   Condition(domain=CartesianDomain({"x": 0.0, "y": [0.0, 1.0]}),
                                   equation=Equation(lambda inp, out: out.extract(["u"]))),
            "bc_right":  Condition(domain=CartesianDomain({"x": 1.0, "y": [0.0, 1.0]}),
                                   equation=Equation(lambda inp, out: out.extract(["u"]))),
        }
        super().__init__()

    @property
    def conditions(self): return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_xx = torch.autograd.grad(grad[:, [0]].sum(), input_, create_graph=True)[0][:, [0]]
        u_yy = torch.autograd.grad(grad[:, [1]].sum(), input_, create_graph=True)[0][:, [1]]
        x, y = input_.extract(["x"]), input_.extract(["y"])
        f = (self.k ** 2 - 2.0 * math.pi ** 2) * torch.sin(math.pi * x) * torch.sin(math.pi * y)
        return u_xx + u_yy + self.k ** 2 * u - f

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        """u(x,y) = sin(pi*x) * sin(pi*y)"""
        return torch.sin(math.pi * coords["x"]) * torch.sin(math.pi * coords["y"])


# ══════════════════════════════════════════════════════════════════════════════
#  PARABOLIC PROBLEMS
# ══════════════════════════════════════════════════════════════════════════════


class BurgersProblem(TimeDependentProblem, SpatialProblem):
    """
    Burgers' equation:
        u_t + u * u_x = nu * u_xx,   x in [-1, 1],  t in [0, 1]
    IC: u(x, 0) = -sin(pi*x),   BC: u(±1, t) = 0
    No closed-form exact solution — numerical reference used.
    """
    output_variables = ["u"]
    spatial_domain  = CartesianDomain({"x": [-1.0, 1.0]})
    temporal_domain = CartesianDomain({"t": [0.0, 1.0]})
    input_labels    = ["x", "t"]
    domain_ranges   = [(-1.0, 1.0), (0.0, 1.0)]

    def __init__(self, nu: float = 0.01 / math.pi):
        self.nu = nu
        self._conditions = {
            "pde": Condition(domain=CartesianDomain({"x": [-1.0, 1.0], "t": [0.0, 1.0]}),
                             equation=Equation(lambda inp, out: self.pde_residual(inp, out))),
            "ic":  Condition(domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                             equation=Equation(lambda inp, out: self.initial_condition(inp, out))),
            "bc_left":  Condition(domain=CartesianDomain({"x": -1.0, "t": [0.0, 1.0]}),
                                  equation=Equation(lambda inp, out: out.extract(["u"]))),
            "bc_right": Condition(domain=CartesianDomain({"x": 1.0, "t": [0.0, 1.0]}),
                                  equation=Equation(lambda inp, out: out.extract(["u"]))),
        }
        super().__init__()

    @property
    def conditions(self): return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u    = output_.extract(["u"])
        u_t  = torch.autograd.grad(u.sum(), input_, create_graph=True)[0][:, [1]]
        u_x  = torch.autograd.grad(u.sum(), input_, create_graph=True)[0][:, [0]]
        u_xx = torch.autograd.grad(u_x.sum(), input_, create_graph=True)[0][:, [0]]
        return u_t + u * u_x - self.nu * u_xx

    def initial_condition(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        return output_.extract(["u"]) + torch.sin(math.pi * input_.extract(["x"]))


class HeatProblem(TimeDependentProblem, SpatialProblem):
    """
    Heat equation:
        u_t = alpha * u_xx,   x in [0, 1],  t in [0, 1]
    IC: u(x,0) = sin(pi*x),   BC: u(0,t) = u(1,t) = 0
    Exact: u = sin(pi*x) * exp(-alpha * pi^2 * t)
    """
    output_variables = ["u"]
    spatial_domain  = CartesianDomain({"x": [0.0, 1.0]})
    temporal_domain = CartesianDomain({"t": [0.0, 1.0]})
    input_labels: List[str] = ["x", "t"]
    domain_ranges: List[Tuple[float, float]] = [(0.0, 1.0), (0.0, 1.0)]

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self._conditions = {
            "pde": Condition(domain=CartesianDomain({"x": [0.0, 1.0], "t": [0.0, 1.0]}),
                             equation=Equation(lambda inp, out: self.pde_residual(inp, out))),
            "ic":  Condition(domain=CartesianDomain({"x": [0.0, 1.0], "t": 0.0}),
                             equation=Equation(lambda inp, out: self.initial_condition(inp, out))),
            "bc_left":  Condition(domain=CartesianDomain({"x": 0.0, "t": [0.0, 1.0]}),
                                  equation=Equation(lambda inp, out: out.extract(["u"]))),
            "bc_right": Condition(domain=CartesianDomain({"x": 1.0, "t": [0.0, 1.0]}),
                                  equation=Equation(lambda inp, out: out.extract(["u"]))),
        }
        super().__init__()

    @property
    def conditions(self): return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u    = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_t  = grad[:, [1]]
        u_xx = torch.autograd.grad(grad[:, [0]].sum(), input_, create_graph=True)[0][:, [0]]
        return u_t - self.alpha * u_xx

    def initial_condition(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        return output_.extract(["u"]) - torch.sin(math.pi * input_.extract(["x"]))

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], alpha: float = 0.05, **kwargs) -> torch.Tensor:
        return torch.sin(math.pi * coords["x"]) * torch.exp(-alpha * math.pi ** 2 * coords["t"])


class AllenCahnProblem(TimeDependentProblem, SpatialProblem):
    """
    Allen-Cahn equation:
        u_t = eps^2 * u_xx + u - u^3,   x in [-1,1],  t in [0,1]
    IC: u(x,0) = x^2 * cos(pi*x),   BC: u(±1,t) = -1
    No closed-form exact solution — numerical reference used.
    """
    output_variables = ["u"]
    spatial_domain  = CartesianDomain({"x": [-1.0, 1.0]})
    temporal_domain = CartesianDomain({"t": [0.0, 1.0]})
    input_labels: List[str] = ["x", "t"]
    domain_ranges: List[Tuple[float, float]] = [(-1.0, 1.0), (0.0, 1.0)]

    def __init__(self, eps: float = 0.01):
        self.eps = eps
        self._conditions = {
            "pde": Condition(domain=CartesianDomain({"x": [-1.0, 1.0], "t": [0.0, 1.0]}),
                             equation=Equation(lambda inp, out: self.pde_residual(inp, out))),
            "ic":  Condition(domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                             equation=Equation(lambda inp, out: self.initial_condition(inp, out))),
            "bc_left":  Condition(domain=CartesianDomain({"x": -1.0, "t": [0.0, 1.0]}),
                                  equation=Equation(lambda inp, out: out.extract(["u"]) + 1.0)),
            "bc_right": Condition(domain=CartesianDomain({"x": 1.0, "t": [0.0, 1.0]}),
                                  equation=Equation(lambda inp, out: out.extract(["u"]) + 1.0)),
        }
        super().__init__()

    @property
    def conditions(self): return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u    = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_t  = grad[:, [1]]
        u_xx = torch.autograd.grad(grad[:, [0]].sum(), input_, create_graph=True)[0][:, [0]]
        return u_t - self.eps ** 2 * u_xx - u + u ** 3

    def initial_condition(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        x = input_.extract(["x"])
        return output_.extract(["u"]) - x ** 2 * torch.cos(math.pi * x)


class FisherKPPProblem(TimeDependentProblem, SpatialProblem):
    """
    Fisher-KPP equation:
        u_t = D * u_xx + r * u * (1 - u),   x in [-5, 5],  t in [0, 1]

    Exact traveling wave (D=1, r=1):
        u(x,t) = 1 / (1 + exp(alpha*(x - c*t)))^2
        alpha = 1/sqrt(6),   c = 5/sqrt(6) ≈ 2.04

    Derivation: substituting ansatz u=(1+exp(alpha*xi))^{-2}, xi=x-ct
    into Fisher equation gives: alpha=1/sqrt(6), c=5/sqrt(6).
    The wave connects u=1 (left, stable state) to u=0 (right, unstable).

    IC: u(x,0) = 1/(1+exp(alpha*x))^2
    BC: exact values at x=±5 (wave has not reached boundaries significantly)
    """
    output_variables = ["u"]
    spatial_domain  = CartesianDomain({"x": [-5.0, 5.0]})
    temporal_domain = CartesianDomain({"t": [0.0, 1.0]})
    input_labels: List[str] = ["x", "t"]
    domain_ranges: List[Tuple[float, float]] = [(-5.0, 5.0), (0.0, 1.0)]

    _alpha: float = 1.0 / math.sqrt(6.0)
    _c:     float = 5.0 / math.sqrt(6.0)

    def __init__(self, D: float = 1.0, r: float = 1.0):
        self.D = D
        self.r = r
        self._conditions = {
            "pde": Condition(domain=CartesianDomain({"x": [-5.0, 5.0], "t": [0.0, 1.0]}),
                             equation=Equation(lambda inp, out: self.pde_residual(inp, out))),
            "ic":  Condition(domain=CartesianDomain({"x": [-5.0, 5.0], "t": 0.0}),
                             equation=Equation(lambda inp, out: self.initial_condition(inp, out))),
            "bc_left":  Condition(domain=CartesianDomain({"x": -5.0, "t": [0.0, 1.0]}),
                                  equation=Equation(lambda inp, out: self.bc_left(inp, out))),
            "bc_right": Condition(domain=CartesianDomain({"x": 5.0, "t": [0.0, 1.0]}),
                                  equation=Equation(lambda inp, out: self.bc_right(inp, out))),
        }
        super().__init__()

    @property
    def conditions(self): return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u    = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_t  = grad[:, [1]]
        u_xx = torch.autograd.grad(grad[:, [0]].sum(), input_, create_graph=True)[0][:, [0]]
        return u_t - self.D * u_xx - self.r * u * (1.0 - u)

    def initial_condition(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        x = input_.extract(["x"])
        return output_.extract(["u"]) - 1.0 / (1.0 + torch.exp(self._alpha * x)) ** 2

    def bc_left(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        t  = input_.extract(["t"])
        xi = self._alpha * (-5.0 - self._c * t)
        return output_.extract(["u"]) - 1.0 / (1.0 + torch.exp(xi)) ** 2

    def bc_right(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        t  = input_.extract(["t"])
        xi = self._alpha * (5.0 - self._c * t)
        return output_.extract(["u"]) - 1.0 / (1.0 + torch.exp(xi)) ** 2

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        """u(x,t) = 1/(1+exp(alpha*(x-c*t)))^2,  alpha=1/sqrt(6), c=5/sqrt(6)"""
        alpha = 1.0 / math.sqrt(6.0)
        c     = 5.0 / math.sqrt(6.0)
        return 1.0 / (1.0 + torch.exp(alpha * (coords["x"] - c * coords["t"]))) ** 2


# ══════════════════════════════════════════════════════════════════════════════
#  HYPERBOLIC PROBLEMS
# ══════════════════════════════════════════════════════════════════════════════


class WaveProblem(TimeDependentProblem, SpatialProblem):
    """
    Wave equation:
        u_tt = c^2 * u_xx,   x in [-1,1],  t in [0,1]
    IC: u(x,0)=sin(pi*x), u_t(x,0)=0,   BC: u(±1,t)=0
    Exact: u = sin(pi*x) * cos(c*pi*t)
    """
    output_variables = ["u"]
    spatial_domain  = CartesianDomain({"x": [-1.0, 1.0]})
    temporal_domain = CartesianDomain({"t": [0.0, 1.0]})
    input_labels: List[str] = ["x", "t"]
    domain_ranges: List[Tuple[float, float]] = [(-1.0, 1.0), (0.0, 1.0)]

    def __init__(self, c: float = 1.0):
        self.c = c
        self._conditions = {
            "pde":    Condition(domain=CartesianDomain({"x": [-1.0, 1.0], "t": [0.0, 1.0]}),
                                equation=Equation(lambda inp, out: self.pde_residual(inp, out))),
            "ic_u":   Condition(domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                                equation=Equation(lambda inp, out: self.ic_displacement(inp, out))),
            "ic_ut":  Condition(domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                                equation=Equation(lambda inp, out: self.ic_velocity(inp, out))),
            "bc_left":  Condition(domain=CartesianDomain({"x": -1.0, "t": [0.0, 1.0]}),
                                  equation=Equation(lambda inp, out: out.extract(["u"]))),
            "bc_right": Condition(domain=CartesianDomain({"x": 1.0, "t": [0.0, 1.0]}),
                                  equation=Equation(lambda inp, out: out.extract(["u"]))),
        }
        super().__init__()

    @property
    def conditions(self): return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u    = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_t  = grad[:, [1]]
        u_tt = torch.autograd.grad(u_t.sum(), input_, create_graph=True)[0][:, [1]]
        u_xx = torch.autograd.grad(grad[:, [0]].sum(), input_, create_graph=True)[0][:, [0]]
        return u_tt - self.c ** 2 * u_xx

    def ic_displacement(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        return output_.extract(["u"]) - torch.sin(math.pi * input_.extract(["x"]))

    def ic_velocity(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u   = output_.extract(["u"])
        u_t = torch.autograd.grad(u.sum(), input_, create_graph=True)[0][:, [1]]
        return u_t

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], c: float = 1.0, **kwargs) -> torch.Tensor:
        return torch.sin(math.pi * coords["x"]) * torch.cos(c * math.pi * coords["t"])


class AdvectionProblem(TimeDependentProblem, SpatialProblem):
    """
    Advection equation:
        u_t + c * u_x = 0,   x in [-1,1],  t in [0,1]
    IC: u(x,0)=sin(pi*x),   BC: u(-1,t)=-sin(pi*c*t)
    Exact: u = sin(pi*(x - c*t))
    """
    output_variables = ["u"]
    spatial_domain  = CartesianDomain({"x": [-1.0, 1.0]})
    temporal_domain = CartesianDomain({"t": [0.0, 1.0]})
    input_labels: List[str] = ["x", "t"]
    domain_ranges: List[Tuple[float, float]] = [(-1.0, 1.0), (0.0, 1.0)]

    def __init__(self, c: float = 1.0):
        self.c = c
        self._conditions = {
            "pde": Condition(domain=CartesianDomain({"x": [-1.0, 1.0], "t": [0.0, 1.0]}),
                             equation=Equation(lambda inp, out: self.pde_residual(inp, out))),
            "ic":  Condition(domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                             equation=Equation(lambda inp, out: self.initial_condition(inp, out))),
            "bc_left": Condition(domain=CartesianDomain({"x": -1.0, "t": [0.0, 1.0]}),
                                 equation=Equation(lambda inp, out: self.bc_inflow(inp, out))),
        }
        super().__init__()

    @property
    def conditions(self): return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u    = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        return grad[:, [1]] + self.c * grad[:, [0]]

    def initial_condition(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        return output_.extract(["u"]) - torch.sin(math.pi * input_.extract(["x"]))

    def bc_inflow(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        t = input_.extract(["t"])
        return output_.extract(["u"]) - (-torch.sin(math.pi * self.c * t))

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], c: float = 1.0, **kwargs) -> torch.Tensor:
        return torch.sin(math.pi * (coords["x"] - c * coords["t"]))


class KleinGordonProblem(TimeDependentProblem, SpatialProblem):
    """
    Klein-Gordon equation:
        u_tt - u_xx + m^2 * u = 0,   x in [-1, 1],  t in [0, 1]

    Differs from Wave by dispersive mass term m^2*u: different frequency
    modes travel at different speeds (dispersion relation: omega^2 = k^2 + m^2).

    IC: u(x,0) = sin(pi*x),  u_t(x,0) = 0
    BC: u(±1, t) = 0  (satisfied since sin(pi*±1) = 0)

    Exact: u = cos(omega*t) * sin(pi*x),  omega = sqrt(pi^2 + m^2)
    """
    output_variables = ["u"]
    spatial_domain  = CartesianDomain({"x": [-1.0, 1.0]})
    temporal_domain = CartesianDomain({"t": [0.0, 1.0]})
    input_labels: List[str] = ["x", "t"]
    domain_ranges: List[Tuple[float, float]] = [(-1.0, 1.0), (0.0, 1.0)]

    def __init__(self, m: float = 1.0):
        self.m = m
        self.omega = math.sqrt(math.pi ** 2 + m ** 2)
        self._conditions = {
            "pde":   Condition(domain=CartesianDomain({"x": [-1.0, 1.0], "t": [0.0, 1.0]}),
                               equation=Equation(lambda inp, out: self.pde_residual(inp, out))),
            "ic_u":  Condition(domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                               equation=Equation(lambda inp, out: self.ic_displacement(inp, out))),
            "ic_ut": Condition(domain=CartesianDomain({"x": [-1.0, 1.0], "t": 0.0}),
                               equation=Equation(lambda inp, out: self.ic_velocity(inp, out))),
            "bc_left":  Condition(domain=CartesianDomain({"x": -1.0, "t": [0.0, 1.0]}),
                                  equation=Equation(lambda inp, out: out.extract(["u"]))),
            "bc_right": Condition(domain=CartesianDomain({"x": 1.0, "t": [0.0, 1.0]}),
                                  equation=Equation(lambda inp, out: out.extract(["u"]))),
        }
        super().__init__()

    @property
    def conditions(self): return self._conditions

    def pde_residual(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u    = output_.extract(["u"])
        grad = torch.autograd.grad(u.sum(), input_, create_graph=True)[0]
        u_t  = grad[:, [1]]
        u_tt = torch.autograd.grad(u_t.sum(), input_, create_graph=True)[0][:, [1]]
        u_xx = torch.autograd.grad(grad[:, [0]].sum(), input_, create_graph=True)[0][:, [0]]
        return u_tt - u_xx + self.m ** 2 * u

    def ic_displacement(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        return output_.extract(["u"]) - torch.sin(math.pi * input_.extract(["x"]))

    def ic_velocity(self, input_: LabelTensor, output_: LabelTensor) -> torch.Tensor:
        u   = output_.extract(["u"])
        u_t = torch.autograd.grad(u.sum(), input_, create_graph=True)[0][:, [1]]
        return u_t

    @staticmethod
    def exact_solution(coords: Dict[str, torch.Tensor], m: float = 1.0, **kwargs) -> torch.Tensor:
        """u(x,t) = cos(omega*t) * sin(pi*x),  omega = sqrt(pi^2 + m^2)"""
        omega = math.sqrt(math.pi ** 2 + m ** 2)
        return torch.cos(omega * coords["t"]) * torch.sin(math.pi * coords["x"])


# ══════════════════════════════════════════════════════════════════════════════
#  REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

PROBLEM_REGISTRY = {
    # Elliptic (3 problems)
    "poisson":      {"cls": PoissonProblem,    "kwargs": {},                    "type": "elliptic"},
    "laplace":      {"cls": LaplaceProblem,    "kwargs": {},                    "type": "elliptic"},
    "helmholtz":    {"cls": HelmholtzProblem,  "kwargs": {"k": 1.0},            "type": "elliptic"},
    # Parabolic (4 problems)
    "burgers":      {"cls": BurgersProblem,    "kwargs": {"nu": 0.01/math.pi},  "type": "parabolic"},
    "heat":         {"cls": HeatProblem,       "kwargs": {"alpha": 0.05},       "type": "parabolic"},
    "allen_cahn":   {"cls": AllenCahnProblem,  "kwargs": {"eps": 0.01},         "type": "parabolic"},
    "fisher_kpp":   {"cls": FisherKPPProblem,  "kwargs": {"D": 1.0, "r": 1.0}, "type": "parabolic"},
    # Hyperbolic (3 problems)
    "wave":         {"cls": WaveProblem,       "kwargs": {"c": 1.0},            "type": "hyperbolic"},
    "advection":    {"cls": AdvectionProblem,  "kwargs": {"c": 1.0},            "type": "hyperbolic"},
    "klein_gordon": {"cls": KleinGordonProblem,"kwargs": {"m": 1.0},            "type": "hyperbolic"},
}