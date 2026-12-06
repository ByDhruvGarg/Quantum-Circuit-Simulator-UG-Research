"""Gate matrices for the state-vector simulator.

CONVENTIONS (read before using these matrices)
----------------------------------------------
1. State vector ordering: LITTLE-ENDIAN, same as Qiskit.
   Qubit 0 is the RIGHTMOST bit of a basis-state index.
   e.g. with 3 qubits, index 1 = |001> means qubit 0 is |1>.

2. Multi-qubit gate matrices are written in TEXTBOOK form with respect to
   the order the qubits are passed in. For a 2-qubit gate applied to
   qubits=[a, b], the matrix acts on the basis |a b> with row/column index
   2*bit_a + bit_b. So CX below has control = first qubit, target = second.
   apply_gate() is responsible for mapping these onto the little-endian
   state vector.

   Note: Qiskit's Operator(...).data prints matrices in little-endian form,
   so they will NOT look identical to these. Compare final states, not raw
   matrices, when testing against Qiskit.
"""

import numpy as np

DTYPE = np.complex128
_SQRT2_INV = 1 / np.sqrt(2)

# ---------------------------------------------------------------------------
# Fixed single-qubit gates (2x2)
# ---------------------------------------------------------------------------
I = np.array([[1, 0], [0, 1]], dtype=DTYPE)
X = np.array([[0, 1], [1, 0]], dtype=DTYPE)
Y = np.array([[0, -1j], [1j, 0]], dtype=DTYPE)
Z = np.array([[1, 0], [0, -1]], dtype=DTYPE)
H = _SQRT2_INV * np.array([[1, 1], [1, -1]], dtype=DTYPE)
S = np.array([[1, 0], [0, 1j]], dtype=DTYPE)
SDG = S.conj().T
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=DTYPE)
TDG = T.conj().T
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=DTYPE)  # sqrt(X)
SXDG = SX.conj().T


# ---------------------------------------------------------------------------
# Parameterised single-qubit gates (2x2)
# ---------------------------------------------------------------------------
def RX(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=DTYPE)


def RY(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=DTYPE)


def RZ(theta):
    return np.array(
        [[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]], dtype=DTYPE
    )


def P(lam):
    """Phase gate: diag(1, e^{i*lam})."""
    return np.array([[1, 0], [0, np.exp(1j * lam)]], dtype=DTYPE)


def U(theta, phi, lam):
    """General single-qubit gate, same definition as Qiskit's U gate."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array(
        [
            [c, -np.exp(1j * lam) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
        ],
        dtype=DTYPE,
    )


# ---------------------------------------------------------------------------
# Two-qubit gates (4x4), basis |q_first q_second>
# ---------------------------------------------------------------------------
def controlled(u):
    """Build a controlled-U: control = first qubit, target = second qubit."""
    u = np.asarray(u, dtype=DTYPE)
    k = u.shape[0]
    out = np.eye(2 * k, dtype=DTYPE)
    out[k:, k:] = u
    return out


CX = controlled(X)
CY = controlled(Y)
CZ = controlled(Z)
CH = controlled(H)
SWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=DTYPE
)


def CRX(theta):
    return controlled(RX(theta))


def CRY(theta):
    return controlled(RY(theta))


def CRZ(theta):
    return controlled(RZ(theta))


def CP(lam):
    return controlled(P(lam))


def RZZ(theta):
    """exp(-i * theta/2 * Z(x)Z), diagonal."""
    a, b = np.exp(-1j * theta / 2), np.exp(1j * theta / 2)
    return np.diag([a, b, b, a]).astype(DTYPE)


# ---------------------------------------------------------------------------
# Three-qubit gates (8x8), basis |q_first q_second q_third>
# ---------------------------------------------------------------------------
CCX = controlled(CX)  # Toffoli: controls = first two qubits, target = third
CSWAP = controlled(SWAP)  # Fredkin: control = first qubit


# ---------------------------------------------------------------------------
# Lookup table: Qiskit instruction name -> matrix (or function of params)
# Used when converting a Qiskit QuantumCircuit into our own gate list.
# ---------------------------------------------------------------------------
GATES = {
    # fixed
    "id": I, "x": X, "y": Y, "z": Z, "h": H,
    "s": S, "sdg": SDG, "t": T, "tdg": TDG, "sx": SX, "sxdg": SXDG,
    "cx": CX, "cy": CY, "cz": CZ, "ch": CH, "swap": SWAP,
    "ccx": CCX, "cswap": CSWAP,
    # parameterised
    "rx": RX, "ry": RY, "rz": RZ, "p": P, "u": U,
    "crx": CRX, "cry": CRY, "crz": CRZ, "cp": CP, "rzz": RZZ,
}


def get_gate(name, params=()):
    """Return the matrix for a gate name, evaluating it if parameterised."""
    try:
        g = GATES[name]
    except KeyError:
        raise NotImplementedError(f"Gate '{name}' is not supported") from None
    return g(*[float(p) for p in params]) if callable(g) else g


def is_unitary(m, atol=1e-10):
    m = np.asarray(m)
    return np.allclose(m.conj().T @ m, np.eye(m.shape[0]), atol=atol)
