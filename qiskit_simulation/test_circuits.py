
# Import NumPy to compare numerical results.
import numpy as np

# Import the functions that build Bell and GHZ circuits.
from circuit_builder import build_bell_circuit, build_ghz_circuit

# Import our Qiskit simulation function.
from simulator import simulate


# TEST 1: BELL CIRCUIT

# Build a Bell circuit containing 2 qubits.
qc = build_bell_circuit()

# Simulate the circuit to calculate amplitudes and probabilities.
amplitudes, probabilities = simulate(qc)

# Define the theoretically expected Bell state vector.
# The expected state is (|00> + |11>) / sqrt(2).
expected = np.array([1, 0, 0, 1]) / np.sqrt(2)

# Check whether the calculated amplitudes match the expected amplitudes.
assert np.allclose(amplitudes, expected)

# Check whether all measurement probabilities add up to 1.
assert np.isclose(sum(probabilities), 1.0)

# Print confirmation if both tests pass.
print("Bell circuit test passed!")


# TEST 2: GHZ CIRCUITS

# Test GHZ circuits with 2 to 5 qubits.
# We use smaller circuits initially to verify correctness quickly.
# This is not a memory limitation, since Qiskit can simulate larger circuits.
# We will test larger circuits later when analyzing runtime and memory scaling.
for n in range(2, 6):

    # Build a GHZ circuit containing n qubits.
    qc = build_ghz_circuit(n)

    # Simulate the circuit to calculate its state vector and probabilities.
    amplitudes, probabilities = simulate(qc)

    # Create the expected state vector containing 2**n complex amplitudes.
    # All amplitudes are initially set to zero.
    expected = np.zeros(2**n, dtype=complex)

    # Set the amplitude of the all-zero basis state to 1/sqrt(2).
    expected[0] = 1 / np.sqrt(2)

    # Set the amplitude of the all-one basis state to 1/sqrt(2).
    expected[-1] = 1 / np.sqrt(2)

    # Verify that every calculated amplitude matches its expected value.
    assert np.allclose(amplitudes, expected)

    # Verify that the total probability equals 1.
    assert np.isclose(sum(probabilities), 1.0)

    # Print confirmation if the current GHZ circuit passes both tests.
    print(f"{n}-qubit GHZ circuit test passed!")
