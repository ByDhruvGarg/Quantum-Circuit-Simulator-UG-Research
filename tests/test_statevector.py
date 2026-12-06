"""Correctness tests: our simulator vs known answers and vs Qiskit."""

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector

from simulator.gates import GATES
from simulator.statevector import simulate

SUPPORTED = sorted(GATES)
METHODS = ["tensor", "naive"]


def qiskit_state(qc):
    return Statevector.from_instruction(qc).data


@pytest.mark.parametrize("method", METHODS)
def test_bell(method):
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert np.allclose(simulate(qc, method), expected)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [2, 3, 4, 5, 8])
def test_ghz(method, n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    expected = np.zeros(2**n)
    expected[0] = expected[-1] = 1 / np.sqrt(2)
    assert np.allclose(simulate(qc, method), expected)


def test_little_endian():
    """X on qubit 0 of 3 qubits must give |001> = index 1, like Qiskit."""
    qc = QuantumCircuit(3)
    qc.x(0)
    assert np.isclose(simulate(qc)[1], 1)


def test_non_adjacent_and_reversed_cx():
    """CX with control above target, and with qubits far apart."""
    qc = QuantumCircuit(4)
    qc.h(3)
    qc.cx(3, 0)
    qc.h(1)
    qc.cx(1, 2)
    qc.ccx(0, 3, 2)
    assert np.allclose(simulate(qc), qiskit_state(qc))


@pytest.mark.parametrize("seed", range(20))
def test_random_vs_qiskit(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 9))
    qc = random_circuit(n, depth=10, max_operands=3, measure=False, seed=seed)
    qc = transpile(qc, basis_gates=SUPPORTED, optimization_level=0)
    mine = simulate(qc)
    assert np.allclose(mine, qiskit_state(qc))
    assert np.isclose(np.linalg.norm(mine), 1)


@pytest.mark.parametrize("seed", range(5))
def test_naive_matches_tensor(seed):
    qc = random_circuit(5, depth=8, max_operands=3, measure=False, seed=seed)
    qc = transpile(qc, basis_gates=SUPPORTED, optimization_level=0)
    assert np.allclose(simulate(qc, "naive"), simulate(qc, "tensor"))
