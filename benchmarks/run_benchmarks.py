"""Benchmarks: measure time, memory and accuracy of our simulator.

Run from the project root:
    python -m benchmarks.run_benchmarks                  # everything (~20 min)
    python -m benchmarks.run_benchmarks --quick          # small sizes (~1 min)
    python -m benchmarks.run_benchmarks --only qubits depth   # chosen experiments
    python -m benchmarks.run_benchmarks --repeats 3      # fewer repeats

Experiments (names for --only):
    qubits    time vs n at fixed depth        -> time_vs_qubits.{csv,png}
    depth     time vs gate count at fixed n   -> time_vs_depth.{csv,png}
    memory    peak memory vs n                -> memory_vs_qubits.{csv,png}
    accuracy  error vs Qiskit on random circuits -> accuracy.csv
    beyond    GHZ(n): ours vs Aer stabilizer/MPS -> beyond_statevector.{csv,png}
    mps       random circuits: ours vs Aer MPS vs depth -> mps_vs_depth.{csv,png}

Times are reported as mean +- standard deviation over the repeats.
"""

import argparse
import csv
import json
import platform
import time
import tracemalloc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qiskit_ref.reference import (
    aer_run,
    aer_timings,
    ghz,
    layered,
    random_supported,
    reference_state,
)
from simulator.statevector import circuit_to_ops, simulate, simulate_ops

OUT = Path(__file__).parent / "results"
SUMMARY = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def run_times(fn, repeats):
    """Wall-clock times of `repeats` runs (after one untimed warm-up)."""
    fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return np.array(ts)


def fit_base(ns, ts):
    """Fit t = c * b^n and return b. Theory predicts b = 2."""
    slope, _ = np.polyfit(ns, np.log2(ts), 1)
    return 2**slope


def write_csv(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def fmt(ts):
    return f"{ts.mean():.4f}+-{ts.std():.4f}s"


# ---------------------------------------------------------------------------
# 1. Time vs number of qubits (depth fixed)
# ---------------------------------------------------------------------------
def exp_qubits(n_max, naive_max, depth, repeats):
    print(f"\n[qubits] time vs n  (depth={depth}, n=2..{n_max}, repeats={repeats})")
    ns, gs, ours, naive, qk, aer = [], [], [], [], [], []
    for n in range(2, n_max + 1):
        qc = layered(n, depth)
        ops = circuit_to_ops(qc)
        # Qiskit's NumPy Statevector is a secondary comparison: fewer repeats
        # at large n keeps the total runtime down.
        ref_reps = repeats if n < 20 else 1
        t_ours = run_times(lambda: simulate_ops(ops, n, "tensor"), repeats)
        t_naive = run_times(lambda: simulate_ops(ops, n, "naive"), 1) if n <= naive_max else None
        t_qk = run_times(lambda: reference_state(qc), ref_reps)
        t_aer = run_times(lambda: aer_run(qc, "statevector"), repeats)
        ns.append(n); gs.append(len(ops)); ours.append(t_ours)
        naive.append(t_naive); qk.append(t_qk); aer.append(t_aer)
        print(f"  n={n:2d} g={len(ops):4d}  ours={fmt(t_ours)}  "
              f"naive={'-' if t_naive is None else f'{t_naive[0]:.4f}s'}  "
              f"qiskit={fmt(t_qk)}  aer={fmt(t_aer)}")

    ns, gs = np.array(ns), np.array(gs)
    write_csv(
        "time_vs_qubits.csv",
        ["n", "gates", "ours_mean_s", "ours_std_s", "naive_s",
         "qiskit_mean_s", "qiskit_std_s", "aer_mean_s", "aer_std_s"],
        [[n, g, o.mean(), o.std(), "" if nv is None else nv[0],
          q.mean(), q.std(), a.mean(), a.std()]
         for n, g, o, nv, q, a in zip(ns, gs, ours, naive, qk, aer)],
    )

    # Fit the per-gate time on the large-n tail (where 2^n work dominates
    # fixed overhead), once per repeat, to get an uncertainty on the base.
    tail = ns >= max(10, n_max - 8)
    per_rep = np.array([[o[r] for o in ours] for r in range(repeats)]) / gs
    bases = np.array([fit_base(ns[tail], per_rep[r, tail]) for r in range(repeats)])
    base, base_sd = bases.mean(), bases.std()
    aer_base = fit_base(ns[tail], np.array([a.mean() for a in aer])[tail] / gs[tail])
    speedup = ours[-1].mean() / aer[-1].mean()
    print(f"  per-gate time ~ ({base:.3f} +- {base_sd:.3f})^n   theory 2^n;"
          f"  Aer base {aer_base:.3f};  Aer speed-up at n={ns[-1]}: {speedup:.1f}x")
    SUMMARY["qubits"] = dict(base=base, base_sd=base_sd, aer_base=aer_base,
                             aer_speedup=speedup, n_max=int(ns[-1]))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    m = lambda xs: [x.mean() for x in xs]
    s = lambda xs: [x.std() for x in xs]
    ax.errorbar(ns, m(ours), yerr=s(ours), fmt="o-", capsize=3, label="ours (tensor)")
    nv = [(n, x[0]) for n, x in zip(ns, naive) if x is not None]
    ax.plot(*zip(*nv), "s-", label="ours (naive full matrix)")
    ax.errorbar(ns, m(qk), yerr=s(qk), fmt="^-", capsize=3, label="Qiskit Statevector")
    ax.errorbar(ns, m(aer), yerr=s(aer), fmt="v-", capsize=3, label="Qiskit Aer statevector")
    c = ours[-1].mean() / (gs[-1] * 2.0 ** ns[-1])
    ax.plot(ns, c * gs * 2.0**ns, "k--", label=r"theory $O(g\cdot 2^n)$")
    ax.set_yscale("log")
    ax.set_xlabel("number of qubits n")
    ax.set_ylabel("time (s), mean ± std")
    ax.set_title(f"Runtime vs qubits (depth {depth}); fitted base {base:.3f} ± {base_sd:.3f}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    save(fig, "time_vs_qubits.png")


# ---------------------------------------------------------------------------
# 2. Time vs gate count (n fixed)
# ---------------------------------------------------------------------------
def exp_depth(n, depths, repeats):
    print(f"\n[depth] time vs gate count  (n={n}, repeats={repeats})")
    gs, ts = [], []
    for d in depths:
        ops = circuit_to_ops(layered(n, d))
        t = run_times(lambda: simulate_ops(ops, n, "tensor"), repeats)
        gs.append(len(ops)); ts.append(t)
        print(f"  depth={d:3d} g={len(ops):5d}  ours={fmt(t)}")
    gs = np.array(gs)
    mean = np.array([t.mean() for t in ts]); sd = np.array([t.std() for t in ts])
    write_csv("time_vs_depth.csv", ["depth", "gates", "ours_mean_s", "ours_std_s"],
              [[d, g, mu, s] for d, g, mu, s in zip(depths, gs, mean, sd)])

    slope, icept = np.polyfit(gs, mean, 1)
    r2 = np.corrcoef(gs, mean)[0, 1] ** 2
    print(f"  linear fit: {slope*1e3:.4f} ms/gate, intercept {icept:.4f}s, R^2={r2:.5f}")
    SUMMARY["depth"] = dict(n=n, ms_per_gate=slope * 1e3, intercept=icept, r2=r2)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(gs, mean, yerr=sd, fmt="o", capsize=3, label="ours (tensor), mean ± std")
    ax.plot(gs, slope * gs + icept, "k--",
            label=f"linear fit: {slope*1e3:.2f} ms/gate, $R^2$={r2:.4f}")
    ax.set_xlabel("number of gates g")
    ax.set_ylabel("time (s)")
    ax.set_title(f"Runtime vs gate count (n = {n})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, "time_vs_depth.png")


# ---------------------------------------------------------------------------
# 3. Peak memory vs number of qubits
# ---------------------------------------------------------------------------
def exp_memory(n_max, naive_max):
    print(f"\n[memory] peak memory vs n  (n=2..{n_max})")
    rows = []
    for n in range(2, n_max + 1):
        ops = circuit_to_ops(layered(n, 1))
        peaks = []
        for method in ("tensor", "naive"):
            if method == "naive" and n > naive_max:
                peaks.append("")
                continue
            tracemalloc.start()
            simulate_ops(ops, n, method)
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        rows.append([n, 16 * 2**n, peaks[0], peaks[1]])
        print(f"  n={n:2d}  one state={16*2**n:>12,d} B  ours={peaks[0]:>12,d} B "
              f"(x{peaks[0]/(16*2**n):.2f})  naive={peaks[1] if peaks[1] == '' else f'{peaks[1]:,d}'}")
    write_csv("memory_vs_qubits.csv",
              ["n", "one_state_bytes", "ours_tensor_peak_bytes", "ours_naive_peak_bytes"], rows)
    SUMMARY["memory"] = dict(ratio_at_max=rows[-1][2] / rows[-1][1], n_max=n_max)

    ns = np.array([r[0] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(ns, [r[2] for r in rows], "o-", label="ours (tensor) peak")
    nv = [(r[0], r[3]) for r in rows if r[3] != ""]
    ax.semilogy(*zip(*nv), "s-", label="ours (naive) peak")
    ax.semilogy(ns, 16 * 2.0**ns, "k--", label=r"one state: $16\cdot 2^n$ B")
    ax.semilogy(ns, 16 * 4.0**ns, "k:", label=r"full matrix: $16\cdot 4^n$ B")
    ax.set_xlabel("number of qubits n")
    ax.set_ylabel("peak memory (bytes)")
    ax.set_title("Peak memory vs qubits")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    save(fig, "memory_vs_qubits.png")


# ---------------------------------------------------------------------------
# 4. Accuracy vs Qiskit over many random circuits
# ---------------------------------------------------------------------------
def exp_accuracy(count, n_max):
    print(f"\n[accuracy] {count} random circuits, n=1..{n_max}, depth 5..30")
    rng = np.random.default_rng(1234)
    rows = []
    for i in range(count):
        n = int(rng.integers(1, n_max + 1))
        d = int(rng.integers(5, 31))
        qc = random_supported(n, d, seed=i, max_operands=3)
        mine, ref = simulate(qc), reference_state(qc)
        err = np.max(np.abs(mine - ref))
        infid = 1 - abs(np.vdot(ref, mine)) ** 2
        normdev = abs(np.linalg.norm(mine) - 1)
        rows.append([i, n, d, len(qc.data), err, infid, normdev])
    write_csv("accuracy.csv",
              ["seed", "n", "depth", "gates", "max_abs_amp_error", "infidelity", "norm_deviation"], rows)
    errs = np.array([r[4] for r in rows]); inf = np.array([r[5] for r in rows])
    nd = np.array([r[6] for r in rows])
    print(f"  max |amp error| = {errs.max():.2e}   median = {np.median(errs):.2e}")
    print(f"  max infidelity  = {inf.max():.2e}   max |norm-1| = {nd.max():.2e}")
    SUMMARY["accuracy"] = dict(count=count, n_max=n_max, max_err=errs.max(),
                               median_err=float(np.median(errs)), max_infid=inf.max(),
                               max_norm_dev=nd.max(), all_close=bool((errs < 1e-8).all()))


# ---------------------------------------------------------------------------
# 5. GHZ beyond the state-vector limit
# ---------------------------------------------------------------------------
def exp_beyond(ours_ns, aer_ns, repeats):
    print("\n[beyond] GHZ(n): ours vs Aer stabilizer vs Aer MPS")
    ours_rows = []
    for n in ours_ns:
        ops = circuit_to_ops(ghz(n))
        t = run_times(lambda: simulate_ops(ops, n, "tensor"), repeats)
        ours_rows.append([n, t.mean()])
        print(f"  ours  n={n:4d}  {fmt(t)}")
    aer_rows = []
    for n in aer_ns:
        qc = ghz(n)
        st = aer_timings(qc, "stabilizer")
        mp = aer_timings(qc, "matrix_product_state")
        aer_rows.append([n, *st, *mp])
        print(f"  aer   n={n:4d}  stabilizer: export={st[0]:.4f}s measure-only={st[1]:.4f}s "
              f"internal={st[2]:.4f}s | mps: export={mp[0]:.4f}s measure-only={mp[1]:.4f}s "
              f"internal={mp[2]:.4f}s")
    write_csv("beyond_statevector.csv",
              ["n", "stab_with_export_s", "stab_measure_only_s", "stab_internal_s",
               "mps_with_export_s", "mps_measure_only_s", "mps_internal_s"], aer_rows)
    write_csv("beyond_statevector_ours.csv", ["n", "ours_mean_s"], ours_rows)
    SUMMARY["beyond"] = dict(aer=aer_rows, ours_max_n=ours_ns[-1])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(*zip(*ours_rows), "o-", label="ours (state vector)")
    a = np.array(aer_rows)
    ax.loglog(a[:, 0], a[:, 2], "s-", label="Aer stabilizer (measure only)")
    ax.loglog(a[:, 0], a[:, 1], "s:", alpha=0.6, label="Aer stabilizer (+ export state)")
    ax.loglog(a[:, 0], a[:, 5], "^-", label="Aer MPS (measure only)")
    ax.axvline(30, color="grey", ls="--")
    ax.text(31, ax.get_ylim()[0] * 3, "state-vector memory wall\n(~30 qubits = 16 GB)",
            fontsize=8, color="grey")
    ax.set_xlabel("number of qubits n (log)")
    ax.set_ylabel("time (s)")
    ax.set_title("GHZ(n): state vector vs stabilizer vs MPS")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "beyond_statevector.png")


# ---------------------------------------------------------------------------
# 6. Random (highly entangling) circuits: ours vs Aer MPS as depth grows
# ---------------------------------------------------------------------------
def exp_mps(n, depths, repeats):
    print(f"\n[mps] random layered circuits, n={n}: ours vs Aer MPS vs Aer statevector")
    rows = []
    for d in depths:
        qc = layered(n, d)
        ops = circuit_to_ops(qc)
        t_ours = run_times(lambda: simulate_ops(ops, n, "tensor"), repeats)
        t_mps = run_times(lambda: aer_run(qc, "matrix_product_state"), repeats)
        t_sv = run_times(lambda: aer_run(qc, "statevector"), repeats)
        rows.append([d, len(ops), t_ours.mean(), t_ours.std(), t_mps.mean(), t_mps.std(),
                     t_sv.mean(), t_sv.std()])
        print(f"  depth={d:3d}  ours={fmt(t_ours)}  aer_mps={fmt(t_mps)}  aer_sv={fmt(t_sv)}")
    write_csv("mps_vs_depth.csv",
              ["depth", "gates", "ours_mean_s", "ours_std_s", "mps_mean_s", "mps_std_s",
               "aer_sv_mean_s", "aer_sv_std_s"], rows)
    SUMMARY["mps"] = dict(n=n, rows=rows)

    r = np.array(rows)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(r[:, 0], r[:, 2], yerr=r[:, 3], fmt="o-", capsize=3, label="ours (state vector)")
    ax.errorbar(r[:, 0], r[:, 4], yerr=r[:, 5], fmt="^-", capsize=3, label="Aer MPS")
    ax.errorbar(r[:, 0], r[:, 6], yerr=r[:, 7], fmt="v-", capsize=3, label="Aer state vector")
    ax.set_yscale("log")
    ax.set_xlabel("circuit depth (layers)")
    ax.set_ylabel("time (s)")
    ax.set_title(f"Entangling random circuits, n = {n}: MPS cost grows with depth")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    save(fig, "mps_vs_depth.png")


# ---------------------------------------------------------------------------
EXPERIMENTS = ["qubits", "depth", "memory", "accuracy", "beyond", "mps"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="small sizes for a fast check")
    p.add_argument("--only", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    global OUT
    if a.quick:  # never overwrite the real results with a smoke test
        OUT = OUT / "quick"
    OUT.mkdir(parents=True, exist_ok=True)
    R = 2 if a.quick else a.repeats
    q = a.quick

    if "qubits" in a.only:
        exp_qubits(n_max=14 if q else 24, naive_max=8 if q else 11, depth=3, repeats=R)
    if "depth" in a.only:
        exp_depth(n=10 if q else 18,
                  depths=[1, 5, 10, 20] if q else [1, 5, 10, 20, 40, 60, 80, 100], repeats=R)
    if "memory" in a.only:
        exp_memory(n_max=14 if q else 24, naive_max=8 if q else 11)
    if "accuracy" in a.only:
        exp_accuracy(count=30 if q else 200, n_max=10)
    if "beyond" in a.only:
        exp_beyond(ours_ns=[2, 4, 8, 12, 16] if q else [2, 4, 8, 12, 16, 20, 24],
                   aer_ns=[10, 50, 100] if q else [10, 50, 100, 250, 500, 1000], repeats=R)
    if "mps" in a.only:
        exp_mps(n=10 if q else 16, depths=[1, 2, 4, 8] if q else [1, 2, 4, 6, 8, 12, 16, 20],
                repeats=2 if q else 3)

    info = dict(platform=platform.platform(), processor=platform.processor(),
                python=platform.python_version(), numpy=np.__version__)
    with open(OUT / "summary.json", "w") as f:
        json.dump(dict(system=info, **SUMMARY), f, indent=2, default=float)
    print(f"\nResults written to {OUT}")


if __name__ == "__main__":
    main()
