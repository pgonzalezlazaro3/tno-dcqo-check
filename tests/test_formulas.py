"""pytest checks for the proposed corrections (run: python -m pytest tests)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checks"))

from dcqo_fix import alpha1_exact_pauli  # noqa: E402
from exact_reference import (  # noqa: E402
    alpha1_by_scan,
    alpha1_dense,
    alpha1_paper,
    alpha1_tno,
    beta_single_spin_exact,
)

RNG = np.random.default_rng(2026)


@pytest.mark.parametrize("h", [1.0, 0.5, -0.7, 2.0])
@pytest.mark.parametrize("lam", [0.1, 0.4, 0.6, 0.9])
def test_y_layer_paper_formula_is_exact_for_one_spin(h, lam):
    bracket = (lam - 1) ** 2 + lam**2 * h**2
    assert beta_single_spin_exact(h, lam) == pytest.approx(h / (2 * bracket), abs=1e-8)


def test_y_layer_shipped_formula_is_not():
    h, lam = 1.0, 0.5
    shipped = h * ((lam - 1) ** 2 + lam**2 * h**2) / 2  # CDLayerY angle / 2
    assert abs(shipped - beta_single_spin_exact(h, lam)) > 0.5


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_alpha1_pauli_matches_dense(n):
    for _ in range(4):
        h = RNG.uniform(-1, 1, n)
        J = np.triu(RNG.uniform(-1, 1, (n, n)), 1)
        for lam in (0.1, 0.5, 0.9):
            assert alpha1_exact_pauli(h, J, lam) == pytest.approx(alpha1_dense(h, J, lam), rel=1e-10)


def test_dense_alpha1_is_the_minimiser():
    h = np.array([0.3, -0.6, 0.9])
    J = np.triu(RNG.uniform(-1, 1, (3, 3)), 1)
    for lam in (0.2, 0.7):
        assert alpha1_by_scan(h, J, lam) == pytest.approx(alpha1_dense(h, J, lam), abs=2e-4)


def test_all_agree_without_couplings():
    h = np.array([0.3, -0.8, 0.5])
    J = np.zeros((3, 3))
    for lam in (0.2, 0.5, 0.8):
        ref = alpha1_dense(h, J, lam)
        assert alpha1_tno(h, J, lam) == pytest.approx(ref, rel=1e-10)
        assert alpha1_paper(h, J, lam) == pytest.approx(ref, rel=1e-10)


def test_paper_R_is_exact_for_two_spins_but_shipped_is_not():
    h = np.array([0.4, -0.9])
    J = np.array([[0.0, 0.7], [0.0, 0.0]])
    lam = 0.5
    ref = alpha1_dense(h, J, lam)
    assert alpha1_paper(h, J, lam) == pytest.approx(ref, rel=1e-12)
    assert abs(alpha1_tno(h, J, lam) - ref) / abs(ref) > 0.05
