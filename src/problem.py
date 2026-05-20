"""Production planning problem definitions and evaluators."""

from __future__ import annotations

from typing import Any, Mapping

from .utils import as_float_params


def profit_x(x1: float, x2: float, params: Mapping[str, Any] | None = None) -> float:
    """Evaluate profit P(x1, x2) in original variables."""

    p = as_float_params(params)
    return p["r1"] * x1 + p["r2"] * x2 - p["c1"] * x1**2 - p["c2"] * x2**2 - p["c12"] * x1 * x2


def objective_x(x1: float, x2: float, params: Mapping[str, Any] | None = None) -> float:
    """Evaluate minimization objective f(x1, x2) = -P(x1, x2)."""

    return -profit_x(x1, x2, params)


def profit_u(u1: float, u2: float, params: Mapping[str, Any] | None = None) -> float:
    """Evaluate scaled profit P(10*u1, 10*u2)."""

    return profit_x(10.0 * u1, 10.0 * u2, params)


def objective_u(u1: float, u2: float, params: Mapping[str, Any] | None = None) -> float:
    """Evaluate scaled minimization objective f(10*u1, 10*u2)."""

    return -profit_u(u1, u2, params)


def constraints_x(x1: float, x2: float, params: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Return residuals for original <= constraints as right side minus left side."""

    p = as_float_params(params)
    return {
        "2*x1 + 3*x2 <= R1": p["R1"] - (2.0 * x1 + 3.0 * x2),
        "4*x1 + 2*x2 <= R2": p["R2"] - (4.0 * x1 + 2.0 * x2),
        "x1 + x2 <= R3": p["R3"] - (x1 + x2),
        "x1 >= 0": x1,
        "x2 >= 0": x2,
        "x1 <= 50": 50.0 - x1,
        "x2 <= 50": 50.0 - x2,
    }


def constraints_u(u1: float, u2: float, params: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Return residuals for scaled <= constraints."""

    _ = as_float_params(params)
    return {
        "2*u1 + 3*u2 <= 12": 12.0 - (2.0 * u1 + 3.0 * u2),
        "4*u1 + 2*u2 <= 16": 16.0 - (4.0 * u1 + 2.0 * u2),
        "u1 + u2 <= 7": 7.0 - (u1 + u2),
        "u1 >= 0": u1,
        "u2 >= 0": u2,
        "u1 <= 5": 5.0 - u1,
        "u2 <= 5": 5.0 - u2,
    }


def constraint_violation_x(x1: float, x2: float, params: Mapping[str, Any] | None = None) -> float:
    """Return total positive violation for original constraints."""

    return float(sum(max(0.0, -residual) for residual in constraints_x(x1, x2, params).values()))


def constraint_violation_u(u1: float, u2: float, params: Mapping[str, Any] | None = None) -> float:
    """Return total positive violation for scaled constraints."""

    return float(sum(max(0.0, -residual) for residual in constraints_u(u1, u2, params).values()))


def is_feasible_x(x1: float, x2: float, params: Mapping[str, Any] | None = None) -> bool:
    """Check feasibility in original variables."""

    return constraint_violation_x(x1, x2, params) <= 1e-7


def is_feasible_u(u1: float, u2: float, params: Mapping[str, Any] | None = None) -> bool:
    """Check feasibility in scaled variables."""

    return constraint_violation_u(u1, u2, params) <= 1e-7


def evaluate_x_solution(x1: float, x2: float, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a standard evaluation dictionary for an x-space solution."""

    return {
        "x1": float(x1),
        "x2": float(x2),
        "u1": float(x1) / 10.0,
        "u2": float(x2) / 10.0,
        "s1": None,
        "s2": None,
        "s3": None,
        "objective_min": float(objective_x(x1, x2, params)),
        "profit": float(profit_x(x1, x2, params)),
        "constraint_violation": float(constraint_violation_x(x1, x2, params)),
        "feasible": bool(is_feasible_x(x1, x2, params)),
    }


def evaluate_u_solution(
    u1: int,
    u2: int,
    s1: int,
    s2: int,
    s3: int,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a standard evaluation dictionary for a decoded QUBO solution."""

    x1 = 10.0 * float(u1)
    x2 = 10.0 * float(u2)
    return {
        "x1": x1,
        "x2": x2,
        "u1": int(u1),
        "u2": int(u2),
        "s1": int(s1),
        "s2": int(s2),
        "s3": int(s3),
        "objective_min": float(objective_x(x1, x2, params)),
        "profit": float(profit_x(x1, x2, params)),
        "constraint_violation": float(constraint_violation_u(u1, u2, params)),
        "feasible": bool(is_feasible_u(u1, u2, params)),
    }
