"""Dense reference values (exponential cost, small n only) used to check the formulas."""

from __future__ import annotations

import itertools

import numpy as np

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)


def op(single, i, n):
    out = np.array([[1.0 + 0j]])
    for k in range(n):
        out = np.kron(out, single if k == i else I2)
    return out


def hamiltonians(h, J):
    """Hz = sum h_i Z_i + sum_{i<j} (J_ij + J_ji) Z_i Z_j and Hx = sum X_i (dense)."""
    n = len(h)
    Hz = sum(h[i] * op(Z, i, n) for i in range(n))
    for i, j in itertools.combinations(range(n), 2):
        jij = J[i, j] + J[j, i]
        if jij:
            Hz = Hz + jij * op(Z, i, n) @ op(Z, j, n)
    Hx = sum(op(X, i, n) for i in range(n))
    return Hz, Hx


def beta_single_spin_exact(h, lam, eps=1e-6):
    """Coefficient of Y in A = i sum_n |d_l n><n| for H = l h Z - (1 - l) X."""

    def eig(l, k):
        w, v = np.linalg.eigh(l * h * Z - (1 - l) * X)
        e = v[:, k]
        return e / np.exp(1j * np.angle(e[np.argmax(abs(e))]))

    A = np.zeros((2, 2), dtype=complex)
    for k in (0, 1):
        d = (eig(lam + eps, k) - eig(lam - eps, k)) / (2 * eps)
        A += 1j * np.outer(d, eig(lam, k).conj())
    return float(np.real(np.trace(A @ Y)) / 2)


def alpha1_dense(h, J, lam):
    """First-order nested-commutator coefficient, -||[H,dH]||^2 / ||[H,[H,dH]]||^2."""
    Hz, Hx = hamiltonians(np.asarray(h, float), np.asarray(J, float))
    H = lam * Hz - (1 - lam) * Hx
    dH = Hz + Hx
    C = H @ dH - dH @ H
    D = H @ C - C @ H
    return -np.linalg.norm(C) ** 2 / np.linalg.norm(D) ** 2


def alpha1_by_scan(h, J, lam, grid=np.linspace(-3, 3, 60001)):
    """Same coefficient found by brute force: minimise ||dH + i[A, H]|| over alpha."""
    Hz, Hx = hamiltonians(np.asarray(h, float), np.asarray(J, float))
    H = lam * Hz - (1 - lam) * Hx
    dH = Hz + Hx
    C = H @ dH - dH @ H
    D = H @ C - C @ H  # with A = i alpha C:  dH + i[A, H] = dH + alpha D
    a2, a1, a0 = np.vdot(D, D).real, 2 * np.vdot(dH, D).real, np.vdot(dH, dH).real
    return float(grid[np.argmin(a2 * grid**2 + a1 * grid + a0)])


def alpha1_tno(h, J, lam):
    """alpha used by CDLayerYZY in tno.quantum.optimization.qubo.solvers 2.0.3."""
    from tno.quantum.optimization.qubo.solvers._dqo.layers_lib import CDLayerYZY

    layer = CDLayerYZY(np.asarray(h, float), np.asarray(J, float))
    R = (1 - 2 * lam) * layer._const1 + lam**2 * layer._const2
    return layer._const3 / R


def alpha1_paper(h, J, lam):
    """Hegade et al. (2022) Eq. (6), read with sum_{i!=j} h_i^2 J_ij^2 over both orders and
    pairs of distinct couplings that share an index (the reading that is exact for n = 2)."""
    n = len(h)
    pairs = list(itertools.combinations(range(n), 2))
    Jm = {p: J[p] + J[p[::-1]] for p in pairs}
    s_h2, s_h4 = np.sum(h**2), np.sum(h**4)
    s_j2 = sum(v**2 for v in Jm.values())
    s_j4 = sum(v**4 for v in Jm.values())
    s_hj = sum((h[i] ** 2 + h[j] ** 2) * Jm[(i, j)] ** 2 for i, j in pairs)
    s_jj = sum(
        Jm[p] ** 2 * Jm[q] ** 2
        for p, q in itertools.product(pairs, pairs)
        if p != q and len(set(p) & set(q)) == 1
    )
    c1 = s_h2 + 8 * s_j2
    R = (1 - 2 * lam) * c1 + lam**2 * (c1 + s_h4 + 2 * s_j4 + 6 * s_hj + 6 * s_jj)
    return -0.25 * (s_h2 + 2 * s_j2) / R
