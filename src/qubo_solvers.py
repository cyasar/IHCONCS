"""Classical solvers for the manually constructed QUBO."""

from __future__ import annotations

import math
import time
from typing import Any, Mapping

import numpy as np

from .problem import evaluate_u_solution
from .qubo_builder import decode_bitstring, qubo_energy


def _bits_to_string(bits: np.ndarray | list[int]) -> str:
    return "".join(str(int(v)) for v in bits)


def _result(method: str, bits: np.ndarray, energy: float, runtime: float, encoding: Mapping[str, Any], params: Mapping[str, Any], history: list[float] | None = None) -> dict[str, Any]:
    decoded = decode_bitstring(bits, encoding)
    evaluation = evaluate_u_solution(decoded["u1"], decoded["u2"], decoded["s1"], decoded["s2"], decoded["s3"], params)
    return {
        "method": method,
        "bitstring": _bits_to_string(bits),
        "qubo_energy": float(energy),
        **evaluation,
        "runtime_sec": float(runtime),
        "energy_history": history or [],
    }


def exact_bruteforce_qubo(Q: np.ndarray, offset: float, encoding: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    """Exhaustively search all 2^18 bitstrings."""

    start = time.perf_counter()
    n = Q.shape[0]
    best_bits: np.ndarray | None = None
    best_energy = math.inf
    for state in range(1 << n):
        bits = np.array([(state >> i) & 1 for i in range(n)], dtype=int)
        energy = qubo_energy(bits, Q, offset)
        if energy < best_energy:
            best_energy = energy
            best_bits = bits.copy()
    runtime = time.perf_counter() - start
    assert best_bits is not None
    return _result("Exact QUBO", best_bits, best_energy, runtime, encoding, params)


def random_search_qubo(
    Q: np.ndarray,
    offset: float,
    encoding: Mapping[str, Any],
    params: Mapping[str, Any],
    n_samples: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample random bitstrings and retain the lowest-energy result."""

    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    n = Q.shape[0]
    best_bits = rng.integers(0, 2, size=n, dtype=int)
    best_energy = qubo_energy(best_bits, Q, offset)
    history = [best_energy]
    for _ in range(max(1, n_samples)):
        bits = rng.integers(0, 2, size=n, dtype=int)
        energy = qubo_energy(bits, Q, offset)
        if energy < best_energy:
            best_energy = energy
            best_bits = bits.copy()
        history.append(best_energy)
    runtime = time.perf_counter() - start
    return _result("Random Search QUBO", best_bits, best_energy, runtime, encoding, params, history)


def simulated_annealing_qubo(
    Q: np.ndarray,
    offset: float,
    encoding: Mapping[str, Any],
    params: Mapping[str, Any],
    n_steps: int = 20000,
    initial_temp: float = 100.0,
    final_temp: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Run single-bit-flip simulated annealing with a geometric schedule."""

    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    n = Q.shape[0]
    bits = rng.integers(0, 2, size=n, dtype=int)
    current_energy = qubo_energy(bits, Q, offset)
    best_bits = bits.copy()
    best_energy = current_energy
    history = [best_energy]
    steps = max(1, int(n_steps))

    for step in range(steps):
        frac = step / max(1, steps - 1)
        temp = initial_temp * (final_temp / initial_temp) ** frac
        candidate = bits.copy()
        flip_index = int(rng.integers(0, n))
        candidate[flip_index] = 1 - candidate[flip_index]
        candidate_energy = qubo_energy(candidate, Q, offset)
        delta = candidate_energy - current_energy
        if delta <= 0.0 or rng.random() < math.exp(-delta / max(temp, 1e-12)):
            bits = candidate
            current_energy = candidate_energy
            if current_energy < best_energy:
                best_energy = current_energy
                best_bits = bits.copy()
        history.append(best_energy)

    runtime = time.perf_counter() - start
    return _result("Simulated Annealing QUBO", best_bits, best_energy, runtime, encoding, params, history)
