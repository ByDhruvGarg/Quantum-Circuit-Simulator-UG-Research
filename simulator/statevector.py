"""Core state-vector simulator.

Conventions (see gates.py): the state is LITTLE-ENDIAN (qubit 0 = rightmost
bit of the index), and a k-qubit gate matrix is in textbook order with
respect to the list `qubits` it is applied to (qubits[0] = most significant).

Two ways to apply a gate are provided:

    apply_gate_naive : builds the full 2^n x 2^n matrix, then multiplies.
                       Time O(4^n) per gate, memory O(4^n).  Baseline only.

    apply_gate       : reshapes the state into an n-dimensional tensor and
                       contracts the small gate only with the axes it acts on.
                       Time O(2^k * 2^n) = O(2^n) per gate for fixed k,
                       memory O(2^n).  This is the real simulator.
"""

import numpy as np

from .gates import DTYPE, get_gate

# Instructions that do nothing to the state vector.
_SKIP = {"barrier", "id", "delay"}


def init_state(n):
    """Return the n-qubit state |00...0> as a length-2^n complex vector."""
    state = np.zeros(2**n, dtype=DTYPE)
    state[0] = 1.0
    return state


# ---------------------------------------------------------------------------
# Method 1: naive full-matrix construction
# ---------------------------------------------------------------------------
def full_operator(gate, qubits, n):
    """Expand a k-qubit gate into the full 2^n x 2^n matrix.

    For every input basis state |i>, read the bits of i on the target qubits
    (the "sub-index"), and copy the matching column of the small gate into
    the big matrix, leaving all other bits untouched.
    """
    k = len(qubits)
    dim = 2**n
    big = np.zeros((dim, dim), dtype=DTYPE)
    for i in range(dim):
        # bits of i on the target qubits, in textbook order (qubits[0] = MSB)
        sub_in = 0
        for q in qubits:
            sub_in = (sub_in << 1) | ((i >> q) & 1)
        # index i with all target bits cleared
        base = i
        for q in qubits:
            base &= ~(1 << q)
        # every possible output pattern on the target qubits
        for sub_out in range(2**k):
            j = base
            for pos, q in enumerate(qubits):
                bit = (sub_out >> (k - 1 - pos)) & 1
                j |= bit << q
            big[j, i] = gate[sub_out, sub_in]
    return big


def apply_gate_naive(state, gate, qubits, n):
    return full_operator(gate, qubits, n) @ state


# ---------------------------------------------------------------------------
# Method 2: tensor contraction (the real algorithm)
# ---------------------------------------------------------------------------
def apply_gate(state, gate, qubits, n):
    """Apply a k-qubit gate to `qubits` of an n-qubit state in O(2^n) time.

    Idea: view the length-2^n vector as an n-dimensional 2x2x...x2 tensor,
    one axis per qubit.  A gate on k qubits only mixes the k corresponding
    axes, so we contract a 2x...x2 (2k axes) gate tensor with just those axes.
    """
    k = len(qubits)
    psi = state.reshape((2,) * n)

    # Little-endian: qubit q is bit q of the index, and in a C-ordered
    # reshape axis 0 is the MOST significant bit, so qubit q -> axis n-1-q.
    axes = [n - 1 - q for q in qubits]

    # Gate as a tensor: first k axes = outputs, last k axes = inputs,
    # both in the order of `qubits`.
    g = np.asarray(gate, dtype=DTYPE).reshape((2,) * (2 * k))

    # Contract gate inputs with the state's target axes.
    # Result has the k output axes first, then the untouched axes.
    out = np.tensordot(g, psi, axes=(list(range(k, 2 * k)), axes))

    # Move the output axes back to where the target qubits live.
    out = np.moveaxis(out, list(range(k)), axes)
    return out.reshape(2**n)


# ---------------------------------------------------------------------------
# Running whole circuits
# ---------------------------------------------------------------------------
def circuit_to_ops(qc):
    """Convert a Qiskit QuantumCircuit into a list of (name, params, qubits)."""
    ops = []
    for inst in qc.data:
        op = inst.operation
        if op.name in _SKIP:
            continue
        qubits = [qc.find_bit(q).index for q in inst.qubits]
        ops.append((op.name, list(op.params), qubits))
    return ops


def simulate_ops(ops, n, method="tensor"):
    """Run a list of (name, params, qubits) on |0...0> and return the state."""
    apply = apply_gate if method == "tensor" else apply_gate_naive
    state = init_state(n)
    for name, params, qubits in ops:
        if name in ("measure", "reset"):
            raise NotImplementedError(f"'{name}' is not supported (pure states only)")
        state = apply(state, get_gate(name, params), qubits, n)
    return state


def simulate(qc, method="tensor"):
    """Simulate a Qiskit QuantumCircuit; return the final state vector.

    Qiskit circuits can carry a global phase (often added by transpile when
    gates are rewritten). It is physically unobservable but is part of the
    exact state vector, so we apply it to match Qiskit amplitude-for-amplitude.
    """
    state = simulate_ops(circuit_to_ops(qc), qc.num_qubits, method)
    phase = float(qc.global_phase)
    return state * np.exp(1j * phase) if phase else state
