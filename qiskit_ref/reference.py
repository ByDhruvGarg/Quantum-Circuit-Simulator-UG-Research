"""Qiskit-based reference: ground-truth states, test circuits, and Aer runs.

Nothing here is part of our simulator. It is only used to check correctness
and to compare performance against established simulators.
"""

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector

from simulator.gates import GATES

SUPPORTED_GATES = sorted(GATES)


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------
def reference_state(qc):
    """Exact final state computed by Qiskit (the answer key)."""
    return Statevector.from_instruction(qc).data


def aer_run(qc, method="statevector"):
    """Run the circuit on Qiskit Aer and return the final state object.

    method: "statevector", "matrix_product_state", or "stabilizer".
    """
    from qiskit_aer import AerSimulator

    sim = AerSimulator(method=method)
    c = qc.copy()
    c.save_state()
    # No transpile: our circuits use gates Aer runs natively, and transpiling
    # against the simulator would cap the width at its 63-qubit coupling map.
    return sim.run(c, shots=1).result().data(0)


def aer_timings(qc, method):
    """Separate Aer's simulation cost from the cost of exporting the state.

    Returns (wall_with_state_export, wall_measure_only, aer_internal_time):
      - wall_with_state_export: run + save_state + convert result to Python
      - wall_measure_only:      run + measure 1 shot (no state is exported)
      - aer_internal_time:      Aer's own C++ timer for the measure-only run
    """
    import time

    from qiskit_aer import AerSimulator

    sim = AerSimulator(method=method)

    t0 = time.perf_counter()
    aer_run(qc, method)
    t_export = time.perf_counter() - t0

    c = qc.copy()
    c.measure_all()
    t0 = time.perf_counter()
    res = sim.run(c, shots=1).result()
    t_measure = time.perf_counter() - t0
    return t_export, t_measure, res.results[0].time_taken


# ---------------------------------------------------------------------------
# Test / benchmark circuits
# ---------------------------------------------------------------------------
def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc


def random_supported(n, depth, seed=0, max_operands=2):
    """Random circuit rewritten into gates our simulator supports."""
    qc = random_circuit(n, depth, max_operands=max_operands, measure=False, seed=seed)
    return transpile(qc, basis_gates=SUPPORTED_GATES, optimization_level=0)


def layered(n, depth, seed=0):
    """Benchmark circuit with a predictable gate count.

    Each layer = one random rotation on every qubit + a CX ladder, so the
    circuit has exactly depth * (2n - 1) gates. This makes the gate count g
    exact for the complexity fit O(g * 2^n).
    """
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for _ in range(depth):
        for q in range(n):
            qc.u(*rng.uniform(0, 2 * np.pi, 3), q)
        for q in range(n - 1):
            qc.cx(q, q + 1)
    return qc
