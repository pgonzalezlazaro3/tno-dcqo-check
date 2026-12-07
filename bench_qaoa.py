"""QAOASolver (tno.quantum.optimization.qubo.solvers 2.0.3) on the same instances.

Configurations:
  shipped      : solver defaults (random init, Adagrad lr 0.01, 100 steps), QUBO as given
  normalised   : QUBO divided by its largest |coefficient| (as DAQO/DCQO do internally),
                 Adam lr 0.05, 200 steps, random init
  daqo-init    : as 'normalised', but gamma, beta start from DAQO's sinusoidal schedule
                 (gamma_k = lambda_k, beta_k = 1 - lambda_k), i.e. the trained circuit starts
                 exactly as the DAQO circuit with the same number of layers
Training uses lightning.qubit with adjoint gradients (exact, same values as the default
backprop, only faster). The ground-state probability of the trained circuit is computed exactly.
Reference: SimulatedAnnealingSolver (D-Wave neal) fraction of 100 reads that are optimal.

Usage:  python bench_qaoa.py [--quick]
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

from instances import FAMILIES, all_energies  # noqa: E402
from tno.quantum.optimization.qubo.components import QUBO  # noqa: E402
from tno.quantum.optimization.qubo.solvers import QAOASolver, SimulatedAnnealingSolver  # noqa: E402
from tno.quantum.optimization.qubo.solvers._dqo._qnode_factory import QNodeFactory  # noqa: E402

FAST = dict(training_device={"name": "lightning.qubit"}, diff_method="adjoint")


def daqo_schedule(p: int) -> tuple[np.ndarray, np.ndarray]:
    lin = np.linspace(0.0, 1.0, p + 2)[1:-1]
    lam = np.sin(0.5 * np.pi * np.sin(0.5 * np.pi * lin) ** 2) ** 2
    return lam, 1 - lam


def trained_distribution(qubo_circuit: QUBO, gamma, beta, p: int) -> np.ndarray:
    h, J, _ = qubo_circuit.to_ising()
    f = QNodeFactory(h, J)
    n = len(h)

    @qml.qnode(qml.device("lightning.qubit", wires=n))
    def probs():
        f.mixer_layer.prep()
        qml.layer(f._qaoa_layer, p, np.asarray(gamma), np.asarray(beta))
        return qml.probs(wires=range(n))

    return np.asarray(probs())


def main(quick: bool) -> None:
    sizes = (6,) if quick else (6, 8)
    depths = (1, 2) if quick else (1, 2, 4)
    n_inst = 2 if quick else 5
    seeds = (0,) if quick else (0, 1)
    rows = []
    t0 = time.time()
    for fam, n in itertools.product(FAMILIES, sizes):
        for inst in range(n_inst):
            q = FAMILIES[fam](n, 1000 * n + inst)
            M = np.asarray(q.matrix, float)
            qn = QUBO(M / np.abs(M).max(), offset=q.offset / np.abs(M).max())
            E = all_energies(q)
            ground = np.isclose(E, E.min(), rtol=1e-9, atol=1e-9 * max(1.0, abs(E.min())))
            span = E.max() - E.min()

            def record(config, p, seed, dist):
                rows.append(dict(family=fam, n=n, instance=inst, layers=p, config=config, seed=seed,
                                 p_ground=float(dist[ground].sum()),
                                 residual=float((dist @ E - E.min()) / span),
                                 p_random=float(ground.mean())))

            for p in depths:
                for seed in seeds:
                    r = QAOASolver(num_layers=p, random_state=seed, **FAST).solve(q)
                    record("shipped", p, seed, trained_distribution(q, r.final_gamma, r.final_beta, p))
                    r = QAOASolver(num_layers=p, num_iter=200, random_state=seed,
                                   optimizer={"name": "adam", "options": {"lr": 0.05}}, **FAST).solve(qn)
                    record("normalised", p, seed, trained_distribution(qn, r.final_gamma, r.final_beta, p))
                g0, b0 = daqo_schedule(p)
                r = QAOASolver(num_layers=p, num_iter=200, init_gamma=g0, init_beta=b0,
                               optimizer={"name": "adam", "options": {"lr": 0.05}}, **FAST).solve(qn)
                record("daqo-init", p, 0, trained_distribution(qn, r.final_gamma, r.final_beta, p))
            sa = SimulatedAnnealingSolver(num_reads=100, random_state=inst).solve(q)
            hits = sum(c for bv, c in zip(sa.freq.bitvectors, sa.freq.num_occurrences)
                       if np.isclose(q.evaluate(bv), E.min(), rtol=1e-9, atol=1e-9 * max(1.0, abs(E.min()))))
            rows.append(dict(family=fam, n=n, instance=inst, layers=0, config="simulated annealing",
                             seed=inst, p_ground=hits / 100, residual=np.nan, p_random=float(ground.mean())))
        print(f"{fam:12s} n={n:2d} done ({time.time() - t0:6.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv(Path("results") / ("qaoa_quick.csv" if quick else "qaoa.csv"), index=False)
    print(df.groupby(["family", "n", "config", "layers"])["p_ground"].mean().unstack("layers").round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
