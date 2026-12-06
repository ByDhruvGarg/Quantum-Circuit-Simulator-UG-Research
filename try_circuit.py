"""Try your own circuit: runs it on our simulator and checks it against Qiskit.

Usage (from the project root):
    python try_circuit.py                 # runs my_circuit() below
    python try_circuit.py path/to.qasm    # runs an OpenQASM 2 file instead

Edit my_circuit() to build whatever you want. Any Qiskit gate works: gates
our simulator doesn't know directly are decomposed by transpile first.
"""

import sys

import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile

from qiskit_ref.reference import SUPPORTED_GATES, reference_state
from simulator.statevector import simulate


def my_circuit():
    # ---- edit below this line ------------------------------------------
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(np.pi / 3, 2)
    qc.cz(1, 2)
    qc.t(0)
    # ---- edit above this line ------------------------------------------
    return qc


def show(qc, mine, ref, tol=1e-10):
    n = qc.num_qubits
    print(qc.draw(output="text"))
    print(f"\n{'basis':>{n + 2}}  {'ours':>24}  {'qiskit':>24}  prob")
    for i, (a, b) in enumerate(zip(mine, ref)):
        if abs(a) > tol or abs(b) > tol:
            print(f"|{i:0{n}b}>  {a.real:+.6f}{a.imag:+.6f}j  "
                  f"{b.real:+.6f}{b.imag:+.6f}j  {abs(a)**2:.2%}")
    fidelity = abs(np.vdot(ref, mine)) ** 2
    match = np.allclose(mine, ref)
    print(f"\nnorm = {np.linalg.norm(mine):.12f}   fidelity = {fidelity:.12f}")
    print("MATCH: our state equals Qiskit's" if match else "MISMATCH: states differ!")


def main():
    if len(sys.argv) > 1:
        qc = qasm2.load(sys.argv[1], custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    else:
        qc = my_circuit()
    qc = qc.remove_final_measurements(inplace=False)
    qc = transpile(qc, basis_gates=SUPPORTED_GATES, optimization_level=0)
    show(qc, simulate(qc), reference_state(qc))


if __name__ == "__main__":
    main()
