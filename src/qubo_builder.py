"""Transparent manual QUBO construction for the scaled problem."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .utils import as_float_params


def get_encoding() -> dict[str, Any]:
    """Return variable names and integer encodings for u and slack variables."""

    variable_names = [
        "u1_b0", "u1_b1", "u1_b2",
        "u2_b0", "u2_b1", "u2_b2",
        "s1_b0", "s1_b1", "s1_b2", "s1_b3",
        "s2_b0", "s2_b1", "s2_b2", "s2_b3", "s2_b4",
        "s3_b0", "s3_b1", "s3_b2",
    ]
    index = {name: i for i, name in enumerate(variable_names)}
    groups = {
        "u1": [("u1_b0", 1), ("u1_b1", 2), ("u1_b2", 4)],
        "u2": [("u2_b0", 1), ("u2_b1", 2), ("u2_b2", 4)],
        "s1": [("s1_b0", 1), ("s1_b1", 2), ("s1_b2", 4), ("s1_b3", 8)],
        "s2": [("s2_b0", 1), ("s2_b1", 2), ("s2_b2", 4), ("s2_b3", 8), ("s2_b4", 16)],
        "s3": [("s3_b0", 1), ("s3_b1", 2), ("s3_b2", 4)],
    }
    return {"variable_names": variable_names, "index": index, "groups": groups}


def decode_bitstring(bitstring: str | list[int] | np.ndarray, encoding: Mapping[str, Any]) -> dict[str, int]:
    """Decode a bitstring into u, x, and slack values."""

    bits = [int(ch) for ch in bitstring] if isinstance(bitstring, str) else [int(v) for v in bitstring]
    values: dict[str, int] = {}
    index = encoding["index"]
    for group, terms in encoding["groups"].items():
        values[group] = int(sum(weight * bits[index[name]] for name, weight in terms))
    values["x1"] = 10 * values["u1"]
    values["x2"] = 10 * values["u2"]
    return values


def add_linear_term(Q: np.ndarray, i: int, coefficient: float) -> None:
    """Add coefficient*z_i to a QUBO matrix."""

    Q[i, i] += coefficient


def add_quadratic_term(Q: np.ndarray, i: int, j: int, coefficient: float) -> None:
    """Add coefficient*z_i*z_j to an upper-triangular QUBO matrix."""

    if i == j:
        add_linear_term(Q, i, coefficient)
    else:
        a, b = sorted((i, j))
        Q[a, b] += coefficient


def add_square_penalty(Q: np.ndarray, linear_expr: Mapping[int, float], constant: float, penalty_lambda: float) -> float:
    """Add lambda*(sum_i a_i z_i + c)^2 to Q and return offset contribution."""

    items = list(linear_expr.items())
    for i, ai in items:
        add_linear_term(Q, i, penalty_lambda * (ai**2 + 2.0 * constant * ai))
    for pos, (i, ai) in enumerate(items):
        for j, aj in items[pos + 1 :]:
            add_quadratic_term(Q, i, j, penalty_lambda * 2.0 * ai * aj)
    return float(penalty_lambda * constant**2)


def _linear_expression(encoding: Mapping[str, Any], weighted_groups: Mapping[str, float]) -> dict[int, float]:
    expr: dict[int, float] = {}
    index = encoding["index"]
    for group, multiplier in weighted_groups.items():
        for name, weight in encoding["groups"][group]:
            expr[index[name]] = expr.get(index[name], 0.0) + float(multiplier) * float(weight)
    return expr


def build_qubo(params: Mapping[str, Any] | None = None) -> tuple[np.ndarray, float, list[str], dict[str, Any]]:
    """Build Q, offset, variable names, and encoding for the 18-variable QUBO."""

    p = as_float_params(params)
    encoding = get_encoding()
    variable_names = list(encoding["variable_names"])
    n = len(variable_names)
    Q = np.zeros((n, n), dtype=float)

    u1 = _linear_expression(encoding, {"u1": 1.0})
    u2 = _linear_expression(encoding, {"u2": 1.0})

    for i, ai in u1.items():
        add_linear_term(Q, i, -10.0 * p["r1"] * ai)
    for i, ai in u2.items():
        add_linear_term(Q, i, -10.0 * p["r2"] * ai)
    for i, ai in u1.items():
        for j, aj in u1.items():
            if i <= j:
                add_quadratic_term(Q, i, j, 100.0 * p["c1"] * ai * aj if i != j else 100.0 * p["c1"] * ai * aj)
            else:
                add_quadratic_term(Q, j, i, 100.0 * p["c1"] * ai * aj)
    for i, ai in u2.items():
        for j, aj in u2.items():
            if i <= j:
                add_quadratic_term(Q, i, j, 100.0 * p["c2"] * ai * aj if i != j else 100.0 * p["c2"] * ai * aj)
            else:
                add_quadratic_term(Q, j, i, 100.0 * p["c2"] * ai * aj)
    for i, ai in u1.items():
        for j, aj in u2.items():
            add_quadratic_term(Q, i, j, 100.0 * p["c12"] * ai * aj)

    offset = 0.0
    offset += add_square_penalty(Q, _linear_expression(encoding, {"u1": 2, "u2": 3, "s1": 1}), -12.0, p["lambda1"])
    offset += add_square_penalty(Q, _linear_expression(encoding, {"u1": 4, "u2": 2, "s2": 1}), -16.0, p["lambda2"])
    offset += add_square_penalty(Q, _linear_expression(encoding, {"u1": 1, "u2": 1, "s3": 1}), -7.0, p["lambda3"])
    return Q, float(offset), variable_names, encoding


def qubo_energy(bitstring: str | list[int] | np.ndarray, Q: np.ndarray, offset: float) -> float:
    """Evaluate QUBO energy z^T Q z + offset."""

    z = np.array([int(ch) for ch in bitstring] if isinstance(bitstring, str) else bitstring, dtype=float)
    return float(z @ Q @ z + offset)


def qubo_to_dataframe(Q: np.ndarray, variable_names: list[str]) -> pd.DataFrame:
    """Return QUBO matrix as a labeled DataFrame."""

    return pd.DataFrame(Q, index=variable_names, columns=variable_names)
