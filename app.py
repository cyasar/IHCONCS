"""Streamlit app for QUBO-based nonlinear constrained optimization."""

from __future__ import annotations

import platform
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.classical_solver import solve_slsqp
from src.pennylane_qaoa_solver import run_pennylane_qaoa
from src.problem import constraints_u
from src.qubo_builder import build_qubo, qubo_to_dataframe
from src.qubo_solvers import exact_bruteforce_qubo, random_search_qubo, simulated_annealing_qubo
from src.utils import default_params
from src.visualization import plot_energy_history, plot_feasible_region, plot_qubo_heatmap, plot_solution_comparison


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def sidebar_params() -> tuple[dict[str, float], dict[str, int]]:
    """Collect Streamlit sidebar controls."""

    defaults = default_params()
    st.sidebar.header("Model Parameters")
    params = {
        "r1": st.sidebar.number_input("r1", value=defaults["r1"], step=1.0),
        "r2": st.sidebar.number_input("r2", value=defaults["r2"], step=1.0),
        "c1": st.sidebar.number_input("c1", value=defaults["c1"], step=0.01, format="%.4f"),
        "c2": st.sidebar.number_input("c2", value=defaults["c2"], step=0.01, format="%.4f"),
        "c12": st.sidebar.number_input("c12", value=defaults["c12"], step=0.01, format="%.4f"),
        "R1": st.sidebar.number_input("R1", value=defaults["R1"], step=1.0),
        "R2": st.sidebar.number_input("R2", value=defaults["R2"], step=1.0),
        "R3": st.sidebar.number_input("R3", value=defaults["R3"], step=1.0),
        "lambda1": st.sidebar.number_input("penalty lambda1", value=defaults["lambda1"], step=100.0),
        "lambda2": st.sidebar.number_input("penalty lambda2", value=defaults["lambda2"], step=100.0),
        "lambda3": st.sidebar.number_input("penalty lambda3", value=defaults["lambda3"], step=100.0),
    }
    st.sidebar.header("Solver Controls")
    controls = {
        "seed": int(st.sidebar.number_input("Random seed", value=42, min_value=0, step=1)),
        "sa_steps": int(st.sidebar.number_input("Simulated annealing steps", value=20000, min_value=100, step=1000)),
        "qaoa_p": int(st.sidebar.number_input("QAOA layers p", value=1, min_value=1, max_value=3, step=1)),
        "qaoa_steps": int(st.sidebar.number_input("QAOA optimization steps", value=50, min_value=1, step=10)),
        "qaoa_shots": int(st.sidebar.number_input("QAOA shots", value=1000, min_value=100, step=100)),
    }
    return params, controls


@st.cache_data(show_spinner=False)
def run_classical(params: dict[str, float]) -> dict:
    return solve_slsqp(params)


@st.cache_data(show_spinner=False)
def run_qubo_classical(params: dict[str, float], seed: int, sa_steps: int) -> tuple[dict, dict, dict, np.ndarray, float, list[str], dict]:
    Q, offset, variable_names, encoding = build_qubo(params)
    exact = exact_bruteforce_qubo(Q, offset, encoding, params)
    random_result = random_search_qubo(Q, offset, encoding, params, n_samples=5000, seed=seed)
    anneal = simulated_annealing_qubo(Q, offset, encoding, params, n_steps=sa_steps, seed=seed)
    return exact, random_result, anneal, Q, offset, variable_names, encoding


def solver_table(results: list[dict]) -> pd.DataFrame:
    """Create a display table for solver results."""

    rows = []
    for result in results:
        rows.append(
            {
                "Method": result.get("method"),
                "u1": result.get("u1"),
                "u2": result.get("u2"),
                "x1": result.get("x1"),
                "x2": result.get("x2"),
                "s1": result.get("s1"),
                "s2": result.get("s2"),
                "s3": result.get("s3"),
                "QUBO Energy": result.get("qubo_energy"),
                "Objective f(x)": result.get("objective_min"),
                "Profit P(x)": result.get("profit"),
                "Constraint Violation": result.get("constraint_violation"),
                "Feasible": result.get("feasible"),
                "Runtime": result.get("runtime_sec"),
            }
        )
    return pd.DataFrame(rows)


def main_screen_table(slsqp: dict, qubo_results: list[dict]) -> pd.DataFrame:
    """Create an on-screen comparison table for immediate review."""

    rows = [
        {
            "Method": "SLSQP",
            "x1": slsqp["x1"],
            "x2": slsqp["x2"],
            "u1": "",
            "u2": "",
            "Profit": slsqp["profit"],
            "Objective": slsqp["objective_min"],
            "Violation": slsqp["constraint_violation"],
            "Feasible": slsqp["feasible"],
            "Runtime sec": slsqp["runtime_sec"],
        }
    ]
    for result in qubo_results:
        rows.append(
            {
                "Method": result.get("method"),
                "x1": result.get("x1"),
                "x2": result.get("x2"),
                "u1": result.get("u1"),
                "u2": result.get("u2"),
                "Profit": result.get("profit"),
                "Objective": result.get("objective_min"),
                "Violation": result.get("constraint_violation"),
                "Feasible": result.get("feasible"),
                "Runtime sec": result.get("runtime_sec"),
            }
        )
    return pd.DataFrame(rows)


def paper_table(slsqp: dict, qubo_results: list[dict]) -> pd.DataFrame:
    """Create and save the paper-ready comparison table."""

    rows = [
        {
            "Method": "SLSQP",
            "x1": slsqp["x1"],
            "x2": slsqp["x2"],
            "s1": "",
            "s2": "",
            "s3": "",
            "Objective f(x)": slsqp["objective_min"],
            "Profit P(x)": slsqp["profit"],
            "Constraint Violation": slsqp["constraint_violation"],
            "Feasible": slsqp["feasible"],
            "Runtime": slsqp["runtime_sec"],
        }
    ]
    for result in qubo_results:
        rows.append(
            {
                "Method": result.get("method"),
                "x1": result.get("x1"),
                "x2": result.get("x2"),
                "s1": result.get("s1"),
                "s2": result.get("s2"),
                "s3": result.get("s3"),
                "Objective f(x)": result.get("objective_min"),
                "Profit P(x)": result.get("profit"),
                "Constraint Violation": result.get("constraint_violation"),
                "Feasible": result.get("feasible"),
                "Runtime": result.get("runtime_sec"),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "paper_table.csv", index=False)
    df.to_csv(RESULTS_DIR / "results.csv", index=False)
    return df


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a small DataFrame as a Markdown table without optional dependencies."""

    headers = [str(column) for column in df.columns]
    rows = [[str(value) for value in row] for row in df.to_numpy()]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    """Render the Streamlit app."""

    st.set_page_config(page_title="QUBO Nonlinear Optimization", layout="wide")
    st.title("QUBO-Based Reformulation of Nonlinear Constrained Optimization Problems")
    params, controls = sidebar_params()

    slsqp = run_classical(params)
    exact, random_result, anneal, Q, offset, variable_names, encoding = run_qubo_classical(params, controls["seed"], controls["sa_steps"])

    tabs = st.tabs([
        "Results Dashboard",
        "Problem Definition",
        "Classical Solution",
        "QUBO Reformulation",
        "QUBO Solvers",
        "PennyLane QAOA Demo",
        "Paper Results",
        "Reproducibility",
    ])

    with tabs[0]:
        st.subheader("Computed Results on Screen")
        q_results = [exact, random_result, anneal]
        screen_df = main_screen_table(slsqp, q_results)
        best_profit = screen_df["Profit"].max()
        best_row = screen_df.loc[screen_df["Profit"].idxmax()]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best method", str(best_row["Method"]))
        c2.metric("Best x1", f"{float(best_row['x1']):.6g}")
        c3.metric("Best x2", f"{float(best_row['x2']):.6g}")
        c4.metric("Best profit", f"{float(best_profit):.6g}")
        st.dataframe(
            screen_df.style.format(
                {
                    "x1": "{:.6g}",
                    "x2": "{:.6g}",
                    "Profit": "{:.6g}",
                    "Objective": "{:.6g}",
                    "Violation": "{:.6g}",
                    "Runtime sec": "{:.6f}",
                },
                na_rep="",
            ),
            use_container_width=True,
        )
        st.plotly_chart(plot_solution_comparison(solver_table(q_results)), use_container_width=True, key="dashboard_solution_comparison")
        st.plotly_chart(
            plot_feasible_region(params, {"SLSQP": slsqp, "Exact QUBO": exact, "SA": anneal}),
            use_container_width=True,
            key="dashboard_feasible_region",
        )
        st.caption("CSV or Excel export can be added later when needed; this screen is for direct result review.")

    with tabs[1]:
        st.subheader("Mathematical Model")
        st.latex(r"P(x_1,x_2)=40x_1+55x_2-0.08x_1^2-0.10x_2^2-0.03x_1x_2")
        st.latex(r"f(x_1,x_2)=-P(x_1,x_2)")
        st.latex(r"2x_1+3x_2\le120,\quad 4x_1+2x_2\le160,\quad x_1+x_2\le70,\quad 0\le x_1,x_2\le50")
        st.latex(r"x_1=10u_1,\quad x_2=10u_2,\quad u_1,u_2\in\{0,1,2,3,4,5\}")
        st.latex(r"2u_1+3u_2+s_1=12,\quad 4u_1+2u_2+s_2=16,\quad u_1+u_2+s_3=7")
        st.dataframe(pd.DataFrame([params]).T.rename(columns={0: "Value"}), use_container_width=True)

    with tabs[2]:
        st.subheader("SLSQP Continuous Solution")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("x1", f"{slsqp['x1']:.6g}")
        c2.metric("x2", f"{slsqp['x2']:.6g}")
        c3.metric("Profit", f"{slsqp['profit']:.6g}")
        c4.metric("Objective", f"{slsqp['objective_min']:.6g}")
        st.write(f"Constraint violation: `{slsqp['constraint_violation']:.6g}`")
        st.write(f"Success: `{slsqp['success']}` | Feasible: `{slsqp['feasible']}` | Message: {slsqp['message']}")
        st.plotly_chart(
            plot_feasible_region(params, {"SLSQP": slsqp, "Exact QUBO": exact, "SA": anneal}),
            use_container_width=True,
            key="classical_feasible_region",
        )

    with tabs[3]:
        st.subheader("QUBO Reformulation")
        density = float(np.count_nonzero(Q) / Q.size)
        st.write(f"Variable names: `{', '.join(variable_names)}`")
        st.write(f"Total binary variables: `{len(variable_names)}`")
        st.write(f"Q matrix shape: `{Q.shape}`")
        st.write(f"Offset: `{offset:.6g}`")
        st.write(f"Q matrix density: `{density:.4f}`")
        st.write(f"Min / max coefficient: `{Q.min():.6g}` / `{Q.max():.6g}`")
        q_df = qubo_to_dataframe(Q, variable_names)
        st.plotly_chart(plot_qubo_heatmap(Q, variable_names), use_container_width=True, key="qubo_heatmap")
        with st.expander("Show Q matrix values on screen"):
            st.dataframe(q_df, use_container_width=True)

    with tabs[4]:
        st.subheader("Classical QUBO Solvers")
        q_results = [exact, random_result, anneal]
        q_df = solver_table(q_results)
        st.dataframe(q_df, use_container_width=True)
        st.plotly_chart(plot_energy_history(anneal["energy_history"]), use_container_width=True, key="sa_energy_history")
        st.plotly_chart(plot_solution_comparison(q_df), use_container_width=True, key="qubo_solution_comparison")
        st.caption(f"Scaled residuals at exact solution: {constraints_u(exact['u1'], exact['u2'], params)}")

    with tabs[5]:
        st.subheader("PennyLane QAOA Demo")
        st.info("This QAOA implementation is a small-scale quantum-oriented demonstration and does not claim quantum advantage.")
        qaoa = run_pennylane_qaoa(
            Q,
            offset,
            encoding,
            params,
            p=controls["qaoa_p"],
            steps=controls["qaoa_steps"],
            shots=controls["qaoa_shots"],
            seed=controls["seed"],
        )
        st.write(f"p layers: `{controls['qaoa_p']}` | optimization steps: `{controls['qaoa_steps']}` | shots: `{controls['qaoa_shots']}`")
        if not qaoa.get("available", False):
            st.warning(qaoa.get("message", "PennyLane QAOA is unavailable."))
        else:
            st.write(f"Best bitstring: `{qaoa['bitstring']}`")
            st.dataframe(solver_table([qaoa]), use_container_width=True)
            if qaoa["energy_history"]:
                st.plotly_chart(plot_energy_history(qaoa["energy_history"]), use_container_width=True, key="qaoa_energy_history")
        st.session_state["qaoa_result"] = qaoa

    with tabs[6]:
        st.subheader("Paper Results")
        qaoa = st.session_state.get("qaoa_result") or run_pennylane_qaoa(
            Q, offset, encoding, params, p=controls["qaoa_p"], steps=controls["qaoa_steps"], shots=controls["qaoa_shots"], seed=controls["seed"]
        )
        df = paper_table(slsqp, [exact, random_result, anneal, qaoa])
        st.dataframe(df, use_container_width=True)
        st.markdown(dataframe_to_markdown(df))
        st.caption(f"Paper table is also kept at `{RESULTS_DIR / 'paper_table.csv'}` for later use.")

    with tabs[7]:
        st.subheader("Reproducibility")
        st.write(f"Python version: `{platform.python_version()}`")
        st.code("pip install -r requirements.txt", language="bash")
        st.code("streamlit run app.py", language="bash")
        st.write("No quantum advantage is claimed. This project demonstrates a reproducible QUBO reformulation and quantum-oriented solution workflow.")


if __name__ == "__main__":
    main()
