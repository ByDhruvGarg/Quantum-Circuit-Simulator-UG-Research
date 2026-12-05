
# Import our circuit-building functions.
from circuit_builder import build_bell_circuit, build_ghz_circuit, build_random

# Import functions for simulation and displaying results.
from simulator import simulate, display_results


# Generate a random circuit with 3 qubits and depth 4.
qc = build_random(3, 4)

# Simulate the circuit and obtain its final state vector.
amplitudes, probabilities = simulate(qc)

# Print a diagram showing the gates in the circuit.
print(qc.draw())

# Display basic information about the circuit.
print("Number of qubits:", qc.num_qubits)
print("Circuit depth:", qc.depth())
print("Number of gates:", qc.size())

# Display the final amplitudes and measurement probabilities.
display_results(qc, amplitudes, probabilities)


# Import functions that construct quantum circuits.
#from circuit_builder import build_bell_circuit,  build_ghz_circuit
# Import the simulation and result-display functions.
#from simulator import simulate, display_results


# Create a GHZ circuit with 3 qubits.
#qc = build_ghz_circuit(3)
#qc = build_bell_circuit()  # Create the two-qubit Bell circuit instead
# Calculate the state vector and probabilities.
#amplitudes, probabilities = simulate(qc)

# Print the quantum circuit diagram.
#print(qc.draw())

# Display only states with non-negligible probabilities.
#display_results(qc, amplitudes, probabilities)
