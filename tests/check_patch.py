"""Run with an environment where patch/suggested-changes.patch has been applied to the installed
package. Checks that the patched DCQOSolver gives exactly the distributions of
dcqo_fix.DCQOSolverVariant (all fixes on), and that build_quantum_script no longer modifies
its input arrays.

  python tests/check_patch.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench_dqo import distribution  # noqa: E402
from dcqo_fix import DCQOSolverVariant  # noqa: E402
from instances import FAMILIES  # noqa: E402
from tno.quantum.optimization.qubo.solvers import DAQOSolver, DCQOSolver  # noqa: E402

worst = 0.0
for fam, make in FAMILIES.items():
    for seed in range(3):
        q = make(8, 77 + seed)
        for L in (3, 8):
            for cd in ("Y", "YZY"):
                a = distribution(DCQOSolver(L, cd_layer=cd), q)
                b = distribution(DCQOSolverVariant(L, cd_layer=cd), q)
                worst = max(worst, float(np.abs(a - b).max()))
print(f"max |patched - reference| over all probabilities: {worst:.2e}")
assert worst < 1e-10

h = np.array([2.0, -1.0, 0.5])
J = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -3.0], [0.0, 0.0, 0.0]])
h0, J0 = h.copy(), J.copy()
DCQOSolver(4).build_quantum_script(J, h)
DAQOSolver(4).build_quantum_script(J, h)
assert np.array_equal(h, h0) and np.array_equal(J, J0), "inputs were modified"
print("inputs unchanged after build_quantum_script: OK")
print("DCQOSolver(5).end_time =", DCQOSolver(5).end_time)
