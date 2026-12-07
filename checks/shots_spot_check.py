"""Spot check: sample through solver.solve (2,000 shots) and compare with the exact
ground-state probabilities in results/dqo.csv (12-qubit portfolio instance 0, 10-qubit
random QUBO instance 3, 16 steps)."""

import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcqo_fix import DCQOSolverVariant  # noqa: E402
from instances import all_energies, portfolio_qubo, random_qubo  # noqa: E402
from tno.quantum.optimization.qubo.solvers import DAQOSolver, DCQOSolver  # noqa: E402

DEV = {"name": "default.qubit", "options": {"shots": 2000}}
for name, q in (("portfolio n=12 #0", portfolio_qubo(12, 12000)), ("random n=10 #3", random_qubo(10, 10003))):
    emin = all_energies(q).min()
    for label, solver in (("DAQO", DAQOSolver(16, device=DEV)),
                          ("DCQO-Y shipped", DCQOSolver(16, device=DEV)),
                          ("DCQO-Y all fixed", DCQOSolverVariant(16, cd_layer="Y", device=DEV))):
        r = solver.solve(q)
        hits = sum(c for bv, c in zip(r.freq.bitvectors, r.freq.num_occurrences)
                   if np.isclose(q.evaluate(bv), emin, rtol=1e-9))
        print(f"{name:18s} {label:17s} optimal in {hits}/2000 shots")
