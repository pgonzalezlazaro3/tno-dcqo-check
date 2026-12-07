"""Benchmark DAQO and DCQO variants from tno.quantum.optimization.qubo.solvers 2.0.3.

For every instance, the circuit is built by the solver itself (``build_quantum_script``) and
its output distribution is computed exactly (no shots). Metrics:
  p_ground : probability of measuring an optimal bitstring
  residual : (<E> - E_min) / (E_max - E_min), 0 is best

Usage:  python bench_dqo.py [--quick | --large]
"""

from __future__ import annotations

import argparse
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml

warnings.filterwarnings("ignore")

from dcqo_fix import DCQOSolverVariant  # noqa: E402
from instances import FAMILIES, all_energies  # noqa: E402
from tno.quantum.optimization.qubo.solvers import DAQOSolver, DCQOSolver  # noqa: E402

VARIANTS = {
    # name: (factory(L) -> solver)
    "DAQO": lambda L: DAQOSolver(L),
    "DCQO-Y shipped": lambda L: DCQOSolver(L, cd_layer="Y"),
    "DCQO-YZY shipped": lambda L: DCQOSolver(L, cd_layer="YZY"),
    "DCQO-Y units fixed": lambda L: DCQOSolverVariant(L, cd_layer="Y", fix_y=False, fix_yzy=False),
    "DCQO-YZY units fixed": lambda L: DCQOSolverVariant(L, cd_layer="YZY", fix_y=False, fix_yzy=False),
    "DCQO-Y all fixed": lambda L: DCQOSolverVariant(L, cd_layer="Y"),
    "DCQO-YZY all fixed": lambda L: DCQOSolverVariant(L, cd_layer="YZY"),
}


def distribution(solver, qubo) -> np.ndarray:
    h, J, _ = qubo.to_ising()
    tape = solver.build_quantum_script(J.copy(), h.copy())
    n = len(h)
    script = qml.tape.QuantumScript(tape.operations, [qml.probs(wires=range(n))])
    return np.asarray(qml.execute([script], qml.device("lightning.qubit", wires=n))[0])


def main(quick: bool, large: bool = False) -> None:
    sizes = (6, 8) if quick else ((14, 16, 18) if large else (6, 8, 10, 12))
    layers = (2, 4, 8) if quick else (2, 4, 8, 16)
    n_inst = 3 if quick else 10
    out = Path("results")
    out.mkdir(exist_ok=True)
    rows = []
    t0 = time.time()
    for fam, n in itertools.product(FAMILIES, sizes):
        for seed in range(5 if (large and n >= 18) else n_inst):
            qubo = FAMILIES[fam](n, 1000 * n + seed)
            E = all_energies(qubo)
            ground = np.isclose(E, E.min(), rtol=1e-9, atol=1e-9 * max(1.0, abs(E.min())))
            span = E.max() - E.min()
            for L, (name, make) in itertools.product(layers, VARIANTS.items()):
                p = distribution(make(L), qubo)
                rows.append(dict(family=fam, n=n, instance=seed, layers=L, variant=name,
                                 p_ground=float(p[ground].sum()),
                                 residual=float((p @ E - E.min()) / span),
                                 p_random=float(ground.mean())))
        print(f"{fam:12s} n={n:2d} done  ({time.time() - t0:6.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / ("dqo_quick.csv" if quick else ("dqo_large.csv" if large else "dqo.csv")), index=False)
    summary = df.groupby(["family", "n", "layers", "variant"])["p_ground"].mean().unstack("variant")
    print(summary[list(VARIANTS)].round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--large", action="store_true", help="14, 16, 18 qubits (5 instances at 18)")
    a = ap.parse_args()
    main(a.quick, a.large)
