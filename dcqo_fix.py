"""Proposed corrections to DCQOSolver in tno.quantum.optimization.qubo.solvers 2.0.3.

Three changes, each kept separate so the benchmark can switch them on one at a time:

1. Time units (``end_time``). Every Trotter step of the TNO circuit applies the Hamiltonian
   for one unit of time (for example ``RZ(2 * lambda * h)`` = exp(-i * 1 * lambda * h Z)).
   The counterdiabatic (CD) term uses lambda_dot = d lambda / dt, so t must be counted in
   the same unit: with the built-in schedules lambda_k = k / (n_layers + 1), that means
   ``end_time = n_layers + 1``. The shipped default is 1000.

2. Y layer coefficient. Hegade et al. (2022) give
       beta_i = h_i / (2 [(lambda - 1)^2 + lambda^2 (h_i^2 + sum_j J_ij^2)]),
   which is the exact gauge potential of a single spin. ``CDLayerY`` multiplies by the
   bracket instead of dividing.

3. YZY layer coefficient. alpha_1 is the first-order nested-commutator coefficient,
       alpha_1 = - ||[H, dH]||^2 / ||[H, [H, dH]]||^2   (Frobenius norms).
   ``CDLayerYZY`` uses a closed form R(t) that differs from this value (by up to about
   40 to 60 percent on small random instances). Here alpha_1 is computed from its
   definition with Pauli-string algebra, which is exact and costs polynomial time.
"""

from __future__ import annotations

import itertools

import numpy as np
import pennylane as qml
from pennylane.pauli import PauliSentence, PauliWord
from tno.quantum.optimization.qubo.solvers import DCQOSolver
from tno.quantum.optimization.qubo.solvers._dqo import _dcqo_solver, layers_lib


# ----------------------------------------------------------------------------- Y layer
class CDLayerYPaper(layers_lib.CDLayerY):
    """CD Y layer with beta_i as in Hegade et al. (2022), Eq. after (4)."""

    def __call__(self, strength: float, strength_grad: float) -> None:
        for i, bias in enumerate(self._external_fields):
            if bias == 0:
                continue
            bracket = (strength - 1) ** 2 + strength**2 * (
                bias**2
                + np.sum(self._interactions[i] ** 2)
                + np.sum(self._interactions[:, i] ** 2)
            )
            beta = bias / (2 * bracket)
            # one unit-time step of lambda_dot * beta * Y: exp(-i lambda_dot beta Y)
            qml.RY(2 * strength_grad * beta, wires=i)


# --------------------------------------------------------------------------- YZY layer
def _ps(terms: dict) -> PauliSentence:
    return PauliSentence({PauliWord(k): v for k, v in terms.items()})


def _ising_sentences(h, J):
    n = len(h)
    hz = {}
    for i in range(n):
        if h[i]:
            hz[((i, "Z"),)] = float(h[i])
    for i, j in itertools.combinations(range(n), 2):
        jij = float(J[i, j]) + float(J[j, i])
        if jij:
            hz[((i, "Z"), (j, "Z"))] = jij
    Hz = PauliSentence({PauliWord(dict(k)): v for k, v in hz.items()})
    Hx = PauliSentence({PauliWord({i: "X"}): 1.0 for i in range(n)})
    return Hz, Hx


def _comm(a: PauliSentence, b: PauliSentence) -> PauliSentence:
    c = a @ b - b @ a
    c.simplify()
    return c


def _inner(a: PauliSentence, b: PauliSentence) -> float:
    """Re Tr(a^dagger b) / 2^n."""
    return float(np.real(sum(np.conj(a[w]) * b[w] for w in a if w in b)))


def alpha1_constants(h, J):
    """Constants so that alpha_1(l) = -c0 / (l^2 a + (1-l)^2 b - 2 l (1-l) c).

    With H = l Hz - (1 - l) Hx and dH = Hz + Hx, the commutator C = [H, dH] = [Hz, Hx]
    does not depend on l, and [H, C] = l P - (1 - l) Q with P = [Hz, C], Q = [Hx, C].
    """
    Hz, Hx = _ising_sentences(np.asarray(h, float), np.asarray(J, float))
    C = _comm(Hz, Hx)
    P = _comm(Hz, C)
    Q = _comm(Hx, C)
    return _inner(C, C), _inner(P, P), _inner(Q, Q), _inner(P, Q)


def alpha1_exact_pauli(h, J, lam):
    c0, a, b, c = alpha1_constants(h, J)
    return -c0 / (lam**2 * a + (1 - lam) ** 2 * b - 2 * lam * (1 - lam) * c)


class CDLayerYZYExact(layers_lib.CDLayerYZY):
    """CD YZY layer (same gates as TNO) with alpha_1 computed exactly."""

    def __init__(self, external_fields, interactions) -> None:  # noqa: D107
        super().__init__(external_fields, interactions)
        self._c = alpha1_constants(self._external_fields, self._interactions)

    def __call__(self, strength: float, strength_grad: float) -> None:
        c0, a, b, c = self._c
        lam = strength
        alpha = -c0 / (lam**2 * a + (1 - lam) ** 2 * b - 2 * lam * (1 - lam) * c)
        angle = -2 * strength_grad * alpha
        for i, bias in enumerate(self._external_fields):
            if bias == 0:
                continue
            qml.RY(2 * angle * bias, wires=i)
        for i in range(self.n_wires):
            for j in range(i + 1, self.n_wires):
                interaction = self._interactions[i, j]
                if interaction == 0:
                    continue
                qml.PauliRot(2 * angle * interaction, "YZ", wires=[i, j])
                qml.PauliRot(2 * angle * interaction, "ZY", wires=[i, j])


# ------------------------------------------------------------------------------ solver
class DCQOSolverVariant(DCQOSolver):
    """DCQOSolver with the three corrections switchable.

    Args:
        fix_units: if True and ``end_time`` is None, use end_time = n_layers + 1.
        fix_y: use the Hegade et al. beta_i in the Y layer.
        fix_yzy: use the exact alpha_1 in the YZY layer.
    """

    def __init__(self, n_layers, *, end_time=None, fix_units=True, fix_y=True,
                 fix_yzy=True, **kwargs):
        if end_time is None:
            end_time = int(n_layers) + 1 if fix_units else 1000.0
        super().__init__(n_layers, end_time=end_time, **kwargs)
        self._fix_y = fix_y
        self._fix_yzy = fix_yzy

    def build_quantum_script(self, interactions, external_fields):
        y_cls, yzy_cls = layers_lib.CDLayerY, layers_lib.CDLayerYZY
        try:
            if self._fix_y:
                _dcqo_solver.CDLayerY = CDLayerYPaper
            if self._fix_yzy:
                _dcqo_solver.CDLayerYZY = CDLayerYZYExact
            return super().build_quantum_script(interactions.copy(), external_fields.copy())
        finally:
            _dcqo_solver.CDLayerY, _dcqo_solver.CDLayerYZY = y_cls, yzy_cls
