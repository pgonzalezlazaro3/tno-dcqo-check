"""Problem instances: random QUBOs, weighted Max-Cut, and TNO portfolio QUBOs."""

from __future__ import annotations

import warnings

import networkx as nx
import numpy as np
from tno.quantum.optimization.qubo.components import QUBO

warnings.filterwarnings("ignore")


def random_qubo(n: int, seed: int) -> QUBO:
    """Dense QUBO with integer entries in [-10, 10] (the style of TNO's own docstring examples)."""
    rng = np.random.default_rng(seed)
    return QUBO(rng.integers(-10, 11, size=(n, n)).astype(float))


def maxcut_qubo(n: int, seed: int) -> QUBO:
    """Weighted Max-Cut on a random 3-regular graph, weights in [0.5, 1.5]. No linear Ising fields."""
    rng = np.random.default_rng(seed)
    g = nx.random_regular_graph(3, n, seed=int(rng.integers(1 << 30)))
    Q = np.zeros((n, n))
    for i, j in g.edges:
        w = rng.uniform(0.5, 1.5)
        i, j = min(i, j), max(i, j)
        Q[i, i] -= w
        Q[j, j] -= w
        Q[i, j] += 2 * w
    return QUBO(Q)


_PORTFOLIO_DF = None


def portfolio_qubo(n: int, seed: int) -> QUBO:
    """TNO portfolio-optimisation QUBO (tno.quantum.problems.portfolio_optimization) on n/2
    randomly chosen assets of TNO's benchmark dataset, k = 2 bits per asset, objectives
    minimise HHI and maximise ROC (formulation 1), plus a capital growth constraint
    (target 1.55), all weights 1."""
    global _PORTFOLIO_DF
    from tno.quantum.problems.portfolio_optimization import PortfolioOptimizer
    from tno.quantum.problems.portfolio_optimization._components._io import PortfolioData

    if n % 2:
        raise ValueError("portfolio instances need an even number of qubits (k = 2)")
    if _PORTFOLIO_DF is None:
        _PORTFOLIO_DF = PortfolioData.from_file("benchmark_dataset").portfolio_df
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(_PORTFOLIO_DF), n // 2, replace=False))
    po = PortfolioOptimizer(_PORTFOLIO_DF.iloc[idx].reset_index(drop=True), k=2)
    po.add_minimize_hhi(weights=[1.0])
    po.add_maximize_roc(formulation=1, weights_roc=[1.0])
    po.add_growth_factor_constraint(growth_target=1.55, weights=[1.0])
    po._qubo_compiler.compile()
    return po._qubo_compiler.make_qubo(1.0, 1.0, 1.0)


FAMILIES = {"random_qubo": random_qubo, "maxcut": maxcut_qubo, "portfolio": portfolio_qubo}


def all_energies(qubo: QUBO) -> np.ndarray:
    """Energy of every bitstring, index k = bitstring with wire 0 as the most significant bit."""
    n = qubo.size
    M = np.asarray(qubo.matrix, float)
    k = np.arange(2**n)
    bits = ((k[:, None] >> (n - 1 - np.arange(n))) & 1).astype(float)
    return np.einsum("ki,ij,kj->k", bits, M, bits) + qubo.offset
