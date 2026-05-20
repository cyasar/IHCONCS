# A QUBO-Based Reformulation and Quantum Solution Framework for Nonlinear Constrained Optimization Problems

This project is a complete, reproducible Python and Streamlit implementation for an academic demonstration of transforming a nonlinear constrained optimization problem into QUBO form and solving it with classical and quantum-oriented methods.

No quantum advantage is claimed. The goal is a transparent workflow: model, scale, encode, build QUBO, validate exactly, compare heuristics, and run a small PennyLane QAOA demonstration.

## Research Motivation

Many nonlinear constrained optimization problems are not directly compatible with binary quadratic optimization solvers. This project shows how a small constrained production-planning model can be reformulated into a Quadratic Unconstrained Binary Optimization problem using integer scaling, binary encodings, and quadratic penalty terms.

## Mathematical Model

The company produces two products with quantities `x1` and `x2`.

Profit maximization:

```text
P(x1, x2) = 40*x1 + 55*x2 - 0.08*x1^2 - 0.10*x2^2 - 0.03*x1*x2
```

Classical minimization:

```text
f(x1, x2) = -40*x1 - 55*x2 + 0.08*x1^2 + 0.10*x2^2 + 0.03*x1*x2
```

Constraints:

```text
2*x1 + 3*x2 <= 120
4*x1 + 2*x2 <= 160
x1 + x2 <= 70
0 <= x1 <= 50
0 <= x2 <= 50
```

The expected continuous validation optimum is `x1=30`, `x2=20`, `Profit=2170`, and `f(x)=-2170`. The program computes this result; it is not returned as a hard-coded solver output.

## QUBO Reformulation

The QUBO demonstration uses scaled integer variables:

```text
x1 = 10*u1
x2 = 10*u2
u1, u2 in {0, 1, 2, 3, 4, 5}
```

Binary encodings:

```text
u1 = b10 + 2*b11 + 4*b12
u2 = b20 + 2*b21 + 4*b22
```

The scaled constraints are converted to equalities with slack variables:

```text
2*u1 + 3*u2 + s1 = 12
4*u1 + 2*u2 + s2 = 16
u1 + u2 + s3 = 7
```

Slack encodings use 4 bits for `s1`, 5 bits for `s2`, and 3 bits for `s3`, yielding 18 binary variables in total.

The penalized QUBO objective is:

```text
F = f(u1, u2)
  + lambda1*(2*u1 + 3*u2 + s1 - 12)^2
  + lambda2*(4*u1 + 2*u2 + s2 - 16)^2
  + lambda3*(u1 + u2 + s3 - 7)^2
```

The QUBO is built manually in `src/qubo_builder.py`; no external QUBO modeling library is used.

## Solvers

Implemented methods:

- SciPy SLSQP for the original continuous constrained model
- Exact brute-force QUBO validation over `2^18` configurations
- Random search over binary configurations
- Simulated annealing with a Metropolis acceptance rule
- PennyLane QAOA demo on `default.qubit`

Qiskit is intentionally not used.

## Streamlit Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

The app contains tabs for problem definition, classical solution, QUBO reformulation, QUBO solvers, PennyLane QAOA, paper results, and reproducibility.

## Reproducibility

The sidebar exposes model parameters, QUBO penalty weights, random seed, simulated annealing steps, and QAOA settings. Paper-ready results are saved to:

```text
results/paper_table.csv
```

Tests can be run with:

```bash
python -m pytest
```

## No Quantum Advantage Statement

This project is a small-scale quantum-oriented demonstration. It does not claim quantum advantage, speedup, or superiority over classical solvers.

## Citation Placeholder

If this project is used in a manuscript, cite it as:

```text
Author(s). "A QUBO-Based Reformulation and Quantum Solution Framework for Nonlinear Constrained Optimization Problems." Year.
```
