# Import the Statevector class from Qiskit.
# We use it to calculate the quantum state after applying gates.
from qiskit.quantum_info import Statevector
# Define a function that accepts any supported quantum circuit.
def simulate(circuit):

    # Simulate the circuit starting from the all-zero state.
    # Qiskit applies each gate in order and returns the final state.
    state = Statevector.from_instruction(circuit)

    # Extract the complex amplitudes from the state vector.
    # For n qubits, there will be 2**n amplitudes.
    amplitudes = state.data

    # Calculate the probability of each basis state.
    # Each probability equals the squared magnitude of its amplitude.
    probabilities = state.probabilities()

    # Return both arrays so we can analyze them elsewhere.
    return amplitudes, probabilities
# Define a function to display simulation results.
def display_results(circuit, amplitudes, probabilities):

    # Find how many qubits our circuit contains.
    n = circuit.num_qubits

    # Loop through every element of the state vector.
    for i in range(len(amplitudes)):

        # Convert the current index into an n-bit binary string.
        # For example, with 3 qubits:
        # 0 becomes "000", 1 becomes "001", 7 becomes "111".
        basis = format(i, f"0{n}b")

        # Only display states with non-negligible probabilities.
        # This avoids printing states whose probabilities are zero
        # or extremely close to zero due to numerical precision.
        if probabilities[i] > 1e-10:

            # Display the state, its complex amplitude,
            # and its probability as a percentage.
            print(
                f"|{basis}> "
                f"Amplitude: {amplitudes[i]:.6f} "
                f"Probability: {probabilities[i]:.2%}"
            )
