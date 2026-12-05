from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

def simulate(circuit):

    state = Statevector.from_instruction(circuit)

    return state.data, state.probabilities()


# Build a circuit
qc = QuantumCircuit(3)

qc.h(0)
qc.cx(0, 1)
qc.cx(1, 2)

# Simulate the circuit
amplitudes, probabilities = simulate(qc)

print(qc.draw())
print("Amplitudes:", amplitudes)
print("Probabilities:", probabilities)

