"""Utility helpers for parameter handling and result tables."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Mapping


@dataclass(frozen=True)
class ProblemParams:
    """Parameters for the production optimization model."""

    r1: float = 40.0
    r2: float = 55.0
    c1: float = 0.08
    c2: float = 0.10
    c12: float = 0.03
    R1: float = 120.0
    R2: float = 160.0
    R3: float = 70.0
    lambda1: float = 1000.0
    lambda2: float = 1000.0
    lambda3: float = 1000.0


def default_params() -> dict[str, float]:
    """Return default model parameters as a mutable dictionary."""

    return asdict(ProblemParams())


def as_float_params(params: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Merge user parameters with defaults and cast numeric values to float."""

    merged = default_params()
    if params:
        merged.update(params)
    return {key: float(value) for key, value in merged.items()}


def format_bool(value: bool) -> str:
    """Format booleans for display in tables."""

    return "Yes" if bool(value) else "No"
