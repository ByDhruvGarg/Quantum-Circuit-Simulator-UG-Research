# Import QuantumCircuit from Qiskit.
#lets us create quantum circuits and add gates.
from qiskit import QuantumCircuit
# Import Qiskit's built-in random circuit generator.
from qiskit.circuit.random import random_circuit
#create a function to build circuits
def build_bell_circuit():
    #quantum circuit containing 2 qubits both in 0 state 
    qc=QuantumCircuit(2)
    #create Hadamard gate to apply to qubit 0
    qc.h(0)
    # Apply a CNOT gate.
    # Qubit 0 is the control, and qubit 1 is the target.
    qc.cx(0, 1)

    return qc
# Define a function that builds a GHZ circuit.
# n represents the number of qubits we want.
def build_ghz_circuit(n):
    qc = QuantumCircuit(n)

    # Apply a Hadamard gate to the first qubit.
    qc.h(0)

    # Connect consecutive qubits using CNOT gates.
    # range(n - 1) generates 0, 1, ..., n-2.
    for i in range(n - 1):

        # Use qubit i as the control.
        # Use qubit i+1 as the target.
        # This extends the entanglement to the next qubit.
        qc.cx(i, i + 1)
    # Return the finished GHZ circuit.
    return qc

# Create a random quantum circuit.
# n is the number of qubits.
# depth is the requested number of gate layers.
def build_random(n, depth):

    # Generate a circuit containing randomly selected gates.
    qc = random_circuit(
        num_qubits=n,     # Number of qubits in the circuit.
        depth=depth,      # Requested circuit depth.
        max_operands=2,   # Use gates acting on at most 2 qubits.
        measure=False,    # Do not include measurement operations.
        seed=42           # Make the results reproducible.
    )

    # Return the completed circuit.
    return qc
