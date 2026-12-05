
# Import NumPy for numerical comparisons.
import numpy as np

# Import our function for generating random circuits.
from circuit_builder import build_random

# Import our Qiskit state-vector simulation function.
from simulator import simulate


# Test circuits with 2, 3, 4, and 5 qubits.
# Small circuits allow us to run these initial checks quickly.
for n in range(2, 6):

    # Generate a random circuit containing n qubits.
    # Each circuit has a requested depth of 4.
    qc = build_random(n, 4)

    # Simulate the circuit.
    amplitudes, probabilities = simulate(qc)

    # Check that the state vector has 2**n elements.
    assert len(amplitudes) == 2**n

    # Check that every probability is nonnegative.
    assert np.all(probabilities >= 0)

    # Check that the probabilities add up to 1.
    assert np.isclose(sum(probabilities), 1.0)

    # Check that probabilities equal the squared
    # magnitudes of their corresponding amplitudes.
    assert np.allclose(probabilities, np.abs(amplitudes)**2)

    # Print confirmation when all checks pass.
    print(f"{n}-qubit random circuit test passed!")
