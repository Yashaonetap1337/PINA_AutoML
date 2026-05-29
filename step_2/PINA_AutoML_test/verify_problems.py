"""
verify_problems.py  —  M1 acceptance gate
=========================================
Run this in your REAL PINA environment (it needs torch; PINA only for imports).

It checks two things that must hold BEFORE trusting any AutoML result:

  (A) Analytical-solution sanity. For every problem that defines
      exact_solution(), we plug the exact solution into the PDE residual and
      the IC/BC residuals and confirm they are ~0 (up to autograd round-off).
      If this fails, the exact_solution and the pde_residual disagree -> any
      relative-L2 number computed against that "exact" solution is meaningless.

  (B) Metadata wiring. condition_specs() keys match conditions, and
      pde_features() returns the full schema.

Usage:
    python verify_problems.py
    python verify_problems.py --problem burgers
    python verify_problems.py --tol 1e-4

Exit code 0 if all pass, 1 otherwise (so it can gate a CI / cluster submit).
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Dict

import torch
from pina import LabelTensor

from problems import PROBLEM_REGISTRY
from problem_mixin import FEATURE_SCHEMA


def _sample(spec: Dict[str, object], n: int, labels):
    cols = []
    for lbl in labels:
        s = spec[lbl]
        if isinstance(s, (list, tuple)):
            lo, hi = s
            cols.append(lo + (hi - lo) * torch.rand(n, 1))
        else:
            cols.append(torch.full((n, 1), float(s)))
    t = torch.cat(cols, dim=1).requires_grad_(True)
    return LabelTensor(t, list(labels))


class ExactModel(torch.nn.Module):
    """A 'network' that returns the analytical solution — used to test that
    the exact solution actually satisfies the equations."""
    def __init__(self, exact_fn, labels, kwargs):
        super().__init__()
        self.exact_fn = exact_fn
        self.labels = labels
        self.kwargs = kwargs
        self._dummy = torch.nn.Parameter(torch.zeros(1))  # so .parameters() is non-empty

    def forward(self, inp: LabelTensor) -> LabelTensor:
        coords = {lbl: inp[:, [i]] for i, lbl in enumerate(self.labels)}
        u = self.exact_fn(coords, **self.kwargs)
        return LabelTensor(u, ["u"])


def check_problem(name: str, tol: float, n: int = 500) -> bool:
    entry = PROBLEM_REGISTRY[name]
    cls, kwargs, ptype = entry["cls"], entry["kwargs"], entry["type"]
    problem = cls(**kwargs)
    labels = cls.input_labels

    ok = True

    # (B) metadata wiring
    specs = problem.condition_specs()
    feats = problem.pde_features()
    cond_names = set(problem.conditions.keys())
    spec_names = set(specs.keys())
    if cond_names != spec_names:
        print(f"  [B] {name}: condition_specs keys {spec_names} != "
              f"conditions {cond_names}")
        ok = False
    missing = [k for k in FEATURE_SCHEMA if k not in feats]
    if missing:
        print(f"  [B] {name}: pde_features missing {missing}")
        ok = False

    # (A) analytical solution satisfies the equations
    exact_fn = getattr(cls, "exact_solution", None)
    if exact_fn is None:
        print(f"  [A] {name:13s} ({ptype:10s}) no exact solution -> "
              f"residual proxy will be used (skipped analytic check)")
        return ok

    model = ExactModel(exact_fn, labels, kwargs)
    worst = 0.0
    for cname, cond in problem.conditions.items():
        pts = _sample(specs[cname], n, labels)
        out = model(pts)
        eq = cond.equation
        try:
            res = eq.residual(pts, out) if hasattr(eq, "residual") else eq(pts, out)
        except TypeError:
            res = eq.equation(pts, out)
        res_t = res.as_subclass(torch.Tensor) if hasattr(res, "as_subclass") else res
        rms = float(torch.sqrt(torch.mean(res_t ** 2)).item())
        worst = max(worst, rms)
        flag = "ok" if rms < tol else "FAIL"
        if rms >= tol:
            ok = False
        print(f"      {name:13s} {cname:10s} residual RMS = {rms:.2e}  [{flag}]")
    print(f"  [A] {name:13s} ({ptype:10s}) worst residual = {worst:.2e}  "
          f"{'PASS' if worst < tol else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", choices=list(PROBLEM_REGISTRY), default=None)
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    names = [args.problem] if args.problem else list(PROBLEM_REGISTRY)
    print(f"Verifying {len(names)} problem(s), tol={args.tol:g}\n")

    all_ok = True
    for name in names:
        all_ok &= check_problem(name, args.tol)
        print()

    if all_ok:
        print("ALL CHECKS PASSED.")
        sys.exit(0)
    print("SOME CHECKS FAILED — fix before running sweeps.")
    sys.exit(1)


if __name__ == "__main__":
    main()
