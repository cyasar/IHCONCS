"""Plotly visualizations for the Streamlit application."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .problem import is_feasible_x, profit_x
from .utils import as_float_params


def plot_feasible_region(params: Mapping[str, Any] | None = None, solutions: Mapping[str, Mapping[str, Any]] | None = None) -> go.Figure:
    """Plot feasible region and optional solver solution markers."""

    p = as_float_params(params)
    x1_vals = np.linspace(0.0, 50.0, 151)
    x2_vals = np.linspace(0.0, 50.0, 151)
    z = np.array([[profit_x(x1, x2, p) if is_feasible_x(x1, x2, p) else np.nan for x1 in x1_vals] for x2 in x2_vals])
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=x1_vals, y=x2_vals, z=z, colorscale="Viridis", colorbar_title="Profit", hoverongaps=False))
    line_x = np.linspace(0, 50, 200)
    constraints = [
        ((p["R1"] - 2.0 * line_x) / 3.0, "2x1 + 3x2 = R1"),
        ((p["R2"] - 4.0 * line_x) / 2.0, "4x1 + 2x2 = R2"),
        (p["R3"] - line_x, "x1 + x2 = R3"),
    ]
    for y, name in constraints:
        fig.add_trace(go.Scatter(x=line_x, y=np.clip(y, 0, 50), mode="lines", name=name))
    if solutions:
        for name, sol in solutions.items():
            if sol and sol.get("x1") is not None and sol.get("x2") is not None:
                fig.add_trace(go.Scatter(x=[sol["x1"]], y=[sol["x2"]], mode="markers+text", text=[name], textposition="top center", marker={"size": 11}, name=name))
    fig.update_layout(title="Feasible Region and Profit Surface", xaxis_title="x1", yaxis_title="x2", height=520)
    fig.update_xaxes(range=[0, 52])
    fig.update_yaxes(range=[0, 52])
    return fig


def plot_qubo_heatmap(Q: np.ndarray, variable_names: list[str]) -> go.Figure:
    """Plot a heatmap of the QUBO matrix."""

    fig = go.Figure(data=go.Heatmap(z=Q, x=variable_names, y=variable_names, colorscale="RdBu", zmid=0.0))
    fig.update_layout(title="QUBO Matrix Heatmap", height=620)
    return fig


def plot_energy_history(history: list[float]) -> go.Figure:
    """Plot best energy over iterations."""

    fig = go.Figure()
    fig.add_trace(go.Scatter(y=history, mode="lines", name="Best energy"))
    fig.update_layout(title="Energy History", xaxis_title="Iteration", yaxis_title="Energy", height=420)
    return fig


def plot_solution_comparison(results_df: pd.DataFrame) -> go.Figure:
    """Plot profit and constraint violation comparison."""

    fig = go.Figure()
    fig.add_trace(go.Bar(x=results_df["Method"], y=results_df["Profit P(x)"], name="Profit"))
    fig.add_trace(go.Bar(x=results_df["Method"], y=results_df["Constraint Violation"], name="Violation", yaxis="y2"))
    fig.update_layout(
        title="Solution Comparison",
        yaxis={"title": "Profit"},
        yaxis2={"title": "Constraint Violation", "overlaying": "y", "side": "right"},
        barmode="group",
        height=430,
    )
    return fig
