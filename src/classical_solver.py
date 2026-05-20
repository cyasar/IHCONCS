"""Classical nonlinear solver based on SciPy SLSQP."""

from __future__ import annotations

import time
from typing import Any, Mapping

import numpy as np
from scipy.optimize import minimize

from .problem import constraint_violation_x, is_feasible_x, objective_x, profit_x
from .utils import as_float_params


def solve_slsqp(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Solve the continuous constrained problem with SLSQP."""

    p = as_float_params(params)
    start = time.perf_counter()
    constraints = [
        {"type": "ineq", "fun": lambda x: p["R1"] - (2.0 * x[0] + 3.0 * x[1])},
        {"type": "ineq", "fun": lambda x: p["R2"] - (4.0 * x[0] + 2.0 * x[1])},
        {"type": "ineq", "fun": lambda x: p["R3"] - (x[0] + x[1])},
    ]
    result = minimize(
        lambda x: objective_x(float(x[0]), float(x[1]), p),
        x0=np.array([20.0, 20.0]),
        method="SLSQP",
        bounds=[(0.0, 50.0), (0.0, 50.0)],
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    runtime = time.perf_counter() - start
    x1, x2 = map(float, result.x)
    return {
        "method": "SLSQP",
        "x1": x1,
        "x2": x2,
        "objective_min": float(objective_x(x1, x2, p)),
        "profit": float(profit_x(x1, x2, p)),
        "constraint_violation": float(constraint_violation_x(x1, x2, p)),
        "feasible": bool(is_feasible_x(x1, x2, p)),
        "success": bool(result.success),
        "message": str(result.message),
        "runtime_sec": float(runtime),
    }
