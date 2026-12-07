"""Would the DCQO corrections survive today's hardware noise?

Each solver circuit is converted to Qiskit, compiled for IBM's 156-qubit Heron r2 device
`fake_marrakesh` (its wiring, native gates and a calibration snapshot of its error rates:
median two-qubit error 3.6e-3, median readout error 9.5e-3), and run on Qiskit Aer with that
noise model, 4,000 shots. Compilation uses Qiskit's optimisation level 3 (fixed seed).

Metric: share of shots that are optimal bitstrings; the noiseless value is stored alongside.

Usage:  python bench_noisy.py [--quick] [--families portfolio,maxcut] [--sizes 6,8]
"""

from __future__ import annotations

import argparse
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from qiskit import transpile  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh  # noqa: E402

from bench_dqo import distribution  # noqa: E402
from dcqo_fix import DCQOSolverVariant  # noqa: E402
from instances import FAMILIES, all_energies  # noqa: E402
from to_qiskit import counts_to_probs, tape_to_qiskit  # noqa: E402
from tno.quantum.optimization.qubo.solvers import DAQOSolver, DCQOSolver  # noqa: E402

VARIANTS = {
    "DAQO": lambda L: DAQOSolver(L),
    "DCQO-Y shipped": lambda L: DCQOSolver(L, cd_layer="Y"),
    "DCQO-Y all fixed": lambda L: DCQOSolverVariant(L, cd_layer="Y"),
    "DCQO-YZY all fixed": lambda L: DCQOSolverVariant(L, cd_layer="YZY"),
}
SHOTS = 4000


def main(quick: bool, families=None, sizes=None) -> None:
    backend = FakeMarrakesh()
    sim = AerSimulator.from_backend(backend, seed_simulator=7)
    sizes = sizes or ((6,) if quick else (6, 8, 10))
    families = families or list(FAMILIES)
    path = Path("results") / ("noisy_quick.csv" if quick else "noisy.csv")
    Path("results").mkdir(exist_ok=True)
    steps = (1, 2, 4) if quick else (1, 2, 3, 4, 6)
    n_inst = 2 if quick else 5
    rows, t0 = [], time.time()
    for fam, n in itertools.product(families, sizes):
        for inst in range(n_inst):
            q = FAMILIES[fam](n, 1000 * n + inst)
            E = all_energies(q)
            ground = np.isclose(E, E.min(), rtol=1e-9, atol=1e-9 * max(1.0, abs(E.min())))
            h, J, _ = q.to_ising()
            for L, (name, make) in itertools.product(steps, VARIANTS.items()):
                solver = make(L)
                tape = solver.build_quantum_script(J.copy(), h.copy())
                compiled = transpile(tape_to_qiskit(tape, n), backend, optimization_level=3,
                                     seed_transpiler=1)
                counts = sim.run(compiled, shots=SHOTS).result().get_counts()
                p_noisy = counts_to_probs(counts, n)
                p_exact = distribution(solver, q)
                rows.append(dict(family=fam, n=n, instance=inst, layers=L, variant=name,
                                 p_ground_noisy=float(p_noisy[ground].sum()),
                                 p_ground_exact=float(p_exact[ground].sum()),
                                 two_qubit_gates=int(compiled.num_nonlocal_gates()),
                                 depth=int(compiled.depth()), p_random=float(ground.mean())))
        pd.DataFrame(rows).to_csv(path, index=False)  # saved after every block
        print(f"{fam:12s} n={n:2d} done ({time.time() - t0:6.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    print(df.groupby(["family", "n", "layers", "variant"])[["p_ground_noisy", "p_ground_exact"]]
          .mean().unstack("variant").round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--families", default=None)
    ap.add_argument("--sizes", default=None)
    a = ap.parse_args()
    main(a.quick, a.families.split(",") if a.families else None,
         tuple(int(x) for x in a.sizes.split(",")) if a.sizes else None)
