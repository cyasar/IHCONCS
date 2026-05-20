"""PennyLane QAOA demonstration for the 18-variable QUBO."""

from __future__ import annotations

import time
from typing import Any, Mapping

import numpy as np

from .problem import evaluate_u_solution
from .qubo_builder import decode_bitstring, qubo_energy


def qubo_to_ising_coefficients(Q: np.ndarray) -> tuple[float, np.ndarray, dict[tuple[int, int], float]]:
    """Convert z^T Q z to Ising form constant + h_i Z_i + J_ij Z_i Z_j."""

    n = Q.shape[0]
    h = np.zeros(n, dtype=float)
    j_coeffs: dict[tuple[int, int], float] = {}
    constant = 0.0

    for i in range(n):
        qii = float(Q[i, i])
        constant += qii / 2.0
        h[i] += -qii / 2.0
    for i in range(n):
        for j in range(i + 1, n):
            qij = float(Q[i, j] + Q[j, i])
            if abs(qij) < 1e-12:
                continue
            constant += qij / 4.0
            h[i] += -qij / 4.0
            h[j] += -qij / 4.0
            j_coeffs[(i, j)] = qij / 4.0
    return float(constant), h, j_coeffs


def _unavailable(message: str) -> dict[str, Any]:
    return {
        "method": "PennyLane QAOA",
        "available": False,
        "message": message,
        "bitstring": "",
        "qubo_energy": None,
        "u1": None,
        "u2": None,
        "x1": None,
        "x2": None,
        "s1": None,
        "s2": None,
        "s3": None,
        "objective_min": None,
        "profit": None,
        "constraint_violation": None,
        "feasible": False,
        "runtime_sec": 0.0,
        "energy_history": [],
    }


def run_pennylane_qaoa(
    Q: np.ndarray,
    offset: float,
    encoding: Mapping[str, Any],
    params: Mapping[str, Any],
    p: int = 1,
    steps: int = 50,
    shots: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a compact PennyLane QAOA demo and return the best sampled bitstring."""

    try:
        import pennylane as qml
        from pennylane import numpy as pnp
    except Exception:
        return _unavailable("PennyLane is not installed or not available.")

    start = time.perf_counter()
    try:
        n = Q.shape[0]
        layers = max(1, int(p))
        opt_steps = max(1, int(steps))
        n_shots = max(1, int(shots))
        np.random.seed(seed)
        constant, h, j_coeffs = qubo_to_ising_coefficients(Q)
        dev = qml.device("default.qubit", wires=n)

        def apply_cost(gamma: Any) -> None:
            for wire, coeff in enumerate(h):
                if abs(float(coeff)) > 1e-12:
                    qml.RZ(2.0 * gamma * coeff, wires=wire)
            for (i, j), coeff in j_coeffs.items():
                qml.CNOT(wires=[i, j])
                qml.RZ(2.0 * gamma * coeff, wires=j)
                qml.CNOT(wires=[i, j])

        def apply_mixer(beta: Any) -> None:
            for wire in range(n):
                qml.RX(2.0 * beta, wires=wire)

        @qml.qnode(dev, interface="autograd")
        def expectation_qnode(theta: Any) -> Any:
            gammas = theta[:layers]
            betas = theta[layers:]
            for wire in range(n):
                qml.Hadamard(wires=wire)
            for layer in range(layers):
                apply_cost(gammas[layer])
                apply_mixer(betas[layer])
            obs_terms = [qml.Identity(0)]
            coeffs = [constant + offset]
            for wire, coeff in enumerate(h):
                if abs(float(coeff)) > 1e-12:
                    obs_terms.append(qml.PauliZ(wire))
                    coeffs.append(float(coeff))
            for (i, j), coeff in j_coeffs.items():
                obs_terms.append(qml.PauliZ(i) @ qml.PauliZ(j))
                coeffs.append(float(coeff))
            return qml.expval(qml.Hamiltonian(coeffs, obs_terms))

        rng = np.random.default_rng(seed)
        theta = pnp.array(rng.uniform(0.0, 0.2, size=2 * layers), requires_grad=True)
        optimizer = qml.AdamOptimizer(stepsize=0.08)
        energy_history: list[float] = []
        for _ in range(opt_steps):
            theta, energy = optimizer.step_and_cost(expectation_qnode, theta)
            energy_history.append(float(energy))

        sample_dev = qml.device("default.qubit", wires=n, shots=n_shots)

        @qml.qnode(sample_dev)
        def sample_qnode(theta_value: Any) -> Any:
            gammas = theta_value[:layers]
            betas = theta_value[layers:]
            for wire in range(n):
                qml.Hadamard(wires=wire)
            for layer in range(layers):
                apply_cost(gammas[layer])
                apply_mixer(betas[layer])
            return qml.sample(wires=range(n))

        samples = np.asarray(sample_qnode(theta))
        if samples.ndim == 1:
            samples = samples.reshape(1, -1)
        best_bits = samples[0].astype(int)
        best_energy = qubo_energy(best_bits, Q, offset)
        for sample in samples:
            bits = sample.astype(int)
            energy = qubo_energy(bits, Q, offset)
            if energy < best_energy:
                best_energy = energy
                best_bits = bits.copy()

        decoded = decode_bitstring(best_bits, encoding)
        evaluation = evaluate_u_solution(decoded["u1"], decoded["u2"], decoded["s1"], decoded["s2"], decoded["s3"], params)
        return {
            "method": "PennyLane QAOA",
            "available": True,
            "message": "Completed.",
            "bitstring": "".join(str(int(v)) for v in best_bits),
            "qubo_energy": float(best_energy),
            **evaluation,
            "runtime_sec": float(time.perf_counter() - start),
            "energy_history": energy_history,
        }
    except Exception as exc:
        result = _unavailable(f"PennyLane QAOA failed gracefully: {exc}")
        result["runtime_sec"] = float(time.perf_counter() - start)
        return result
