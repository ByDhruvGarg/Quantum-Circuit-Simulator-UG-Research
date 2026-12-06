# Development and Scaling Analysis of a Classical State-Vector Quantum Circuit Simulator

A quantum circuit simulator written in Python with NumPy. It takes a circuit and computes the exact final state vector, checks the result against Qiskit, and measures how runtime and memory grow with circuit size.

- **Algorithm:** each gate is applied by tensor contraction on only the qubits it acts on.
- **Complexity:** time O(g · 2ⁿ) and memory O(2ⁿ), for n qubits and g gates.
- **Measured:** per-gate time grows as (2.019 ± 0.013)ⁿ, time is linear in gate count (R² = 0.995), peak memory is 3 × 16·2ⁿ bytes, and results agree with Qiskit to about 10⁻¹⁵.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Run every command below from the project root.

## Run the tests

```bash
python -m pytest tests
```

There are 39 tests. They check Bell and GHZ states, qubit ordering, and multi-qubit gates, and compare 20 random circuits against Qiskit amplitude by amplitude.

## Try your own circuit

Edit `my_circuit()` in `try_circuit.py`, then run:

```bash
python try_circuit.py
```

Or run an OpenQASM 2 file:

```bash
python try_circuit.py path/to/circuit.qasm
```

It prints the circuit, our amplitudes next to Qiskit's, the fidelity, and **MATCH** or **MISMATCH**. Any Qiskit gate works: gates we don't implement directly are decomposed into ones we do.

## Use the simulator in code

```python
from qiskit import QuantumCircuit
from simulator.statevector import simulate

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
state = simulate(qc)              # numpy array of 2**n complex amplitudes
naive = simulate(qc, "naive")     # slow full-matrix method, for comparison
```

## Run the benchmarks

```bash
python -m benchmarks.run_benchmarks --quick                 # small sizes, ~10 s
python -m benchmarks.run_benchmarks                         # full run, ~25 min, up to ~1 GB RAM
python -m benchmarks.run_benchmarks --only accuracy mps     # just some experiments
python -m benchmarks.run_benchmarks --repeats 3             # fewer repeats, faster
```

The experiments are `qubits`, `depth`, `memory`, `accuracy`, `beyond` and `mps`. Results (CSV and PNG) are written to `benchmarks/results/`. A `--quick` run writes to `benchmarks/results/quick/`, which is git-ignored, so it never overwrites the real results.

The committed results in `benchmarks/results/` come from a full run on an AMD Ryzen 5 8640HS (6 cores / 12 threads, 15.3 GB RAM, Windows 11). Timings on other machines will differ, but the scaling should not.

## Project structure

```
simulator/              our simulator (NumPy only)
  gates.py                gate matrices: 28 gates, plus the name lookup
  statevector.py          apply_gate (tensor), apply_gate_naive, simulate
qiskit_ref/             reference only, not part of the simulator
  reference.py            Qiskit ground truth, Qiskit Aer runs, test circuits
tests/
  test_statevector.py     correctness tests
benchmarks/
  run_benchmarks.py       timing, memory and accuracy experiments
  results/                CSV data, plots, full_run.log
try_circuit.py          run any circuit and compare it with Qiskit
requirements.txt        dependencies
```

## Conventions

- **Qubit order** is little-endian, as in Qiskit: qubit 0 is the rightmost bit of a basis-state index.
- **Multi-qubit gate matrices** are written in textbook order for the qubits they're applied to. For example, `CX` on `[control, target]`.
