"""Run DAQO and DCQO circuits on a real quantum computer (or a local noisy stand-in).

Circuits are built by TNO's solvers exactly as in the benchmark, converted to Qiskit,
compiled for the chosen device and run with 4,000 shots. Counts are saved to
results/hardware_<backend>.json and summarised.

Setup on your own computer (once):
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements-hardware.txt
  Quantum Inspire:  qi login            (opens the browser; the key stays on your computer)
  IBM Quantum:      python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; \
                    S.save_account(channel='ibm_quantum_platform', token='PASTE_KEY', set_as_default=True)"

Usage:
    python run_hardware.py --target local                # rehearsal, no account needed
    python run_hardware.py --target qi --list            # show Quantum Inspire backends
    python run_hardware.py --target qi --device "Tuna-17"
    python run_hardware.py --target ibm --device ibm_kingston
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from qiskit import transpile

warnings.filterwarnings("ignore")

from dcqo_fix import DCQOSolverVariant  # noqa: E402
from instances import FAMILIES, all_energies  # noqa: E402
from to_qiskit import counts_to_probs, tape_to_qiskit  # noqa: E402
from tno.quantum.optimization.qubo.solvers import DAQOSolver, DCQOSolver  # noqa: E402

VARIANTS = {
    "DAQO": lambda L: DAQOSolver(L),
    "DCQO-Y shipped": lambda L: DCQOSolver(L, cd_layer="Y"),
    "DCQO-Y all fixed": lambda L: DCQOSolverVariant(L, cd_layer="Y"),
}


def get_backend(target: str, device: str | None):
    if target == "local":
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

        return AerSimulator.from_backend(FakeMarrakesh(), seed_simulator=7), "local_fake_marrakesh"
    if target == "qi":
        from qiskit_quantuminspire.qi_provider import QIProvider

        provider = QIProvider()
        return provider.get_backend(device), f"qi_{device}"
    if target == "ibm":
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService()
        backend = service.backend(device) if device else service.least_busy(operational=True, simulator=False)
        return backend, f"ibm_{backend.name}"
    raise ValueError(target)


def run(backend, target, circuits, shots):
    if target == "ibm":
        from qiskit_ibm_runtime import SamplerV2

        job = SamplerV2(mode=backend).run(circuits, shots=shots)
        print("IBM job id:", job.job_id(), "(you can close this window; results stay on IBM's site)")
        return [r.data.meas.get_counts() for r in job.result()]
    try:
        result = backend.run(circuits, shots=shots).result()
        return [result.get_counts(i) for i in range(len(circuits))]
    except Exception as err:  # some backends take one circuit per job
        if target == "local":
            raise
        print(f"batch submission failed ({err}); sending circuits one by one")
        out = []
        for i, qc in enumerate(circuits):
            out.append(backend.run(qc, shots=shots).result().get_counts())
            print(f"  {i + 1}/{len(circuits)}", flush=True)
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["local", "qi", "ibm"], required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--family", default="portfolio")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--steps", default="2,3,4")
    ap.add_argument("--instances", default="0,1,2")
    ap.add_argument("--shots", type=int, default=4000)
    a = ap.parse_args()

    if a.list and a.target == "qi":
        from qiskit_quantuminspire.qi_provider import QIProvider

        for b in QIProvider().backends():
            print(b.name, b.num_qubits)
        return

    backend, tag = get_backend(a.target, a.device)
    steps = [int(s) for s in a.steps.split(",")]
    insts = [int(s) for s in a.instances.split(",")]
    labels, circuits, meta = [], [], {}
    for inst in insts:
        q = FAMILIES[a.family](a.n, 1000 * a.n + inst)
        E = all_energies(q)
        ground = np.isclose(E, E.min(), rtol=1e-9, atol=1e-9 * max(1.0, abs(E.min())))  # same test as the benchmark
        meta[inst] = dict(E_min=float(E.min()), ground=[int(k) for k in np.flatnonzero(ground)])
        h, J, _ = q.to_ising()
        for L in steps:
            for name, make in VARIANTS.items():
                tape = make(L).build_quantum_script(J.copy(), h.copy())
                qc = transpile(tape_to_qiskit(tape, a.n), backend, optimization_level=3, seed_transpiler=1)
                circuits.append(qc)
                labels.append(dict(instance=inst, steps=L, variant=name, two_qubit_gates=int(qc.num_nonlocal_gates())))
    print(f"{len(circuits)} circuits, two-qubit gates per circuit: "
          f"{min(l['two_qubit_gates'] for l in labels)} to {max(l['two_qubit_gates'] for l in labels)}")
    t0 = time.time()
    all_counts = run(backend, a.target, circuits, a.shots)
    print(f"done in {time.time() - t0:.0f} s")

    out = []
    for lab, counts in zip(labels, all_counts):
        p = counts_to_probs(counts, a.n)
        lab["p_ground"] = float(p[meta[lab["instance"]]["ground"]].sum())
        lab["counts"] = counts
        out.append(lab)
    Path("results").mkdir(exist_ok=True)
    path = Path("results") / f"hardware_{tag}.json"
    path.write_text(json.dumps(dict(backend=tag, family=a.family, n=a.n, shots=a.shots,
                                    date=time.strftime("%Y-%m-%d %H:%M"), meta=meta, runs=out), indent=1))
    print(f"saved {path}\n\nShare of shots that are optimal (mean over instances):")
    for L in steps:
        row = [np.mean([r["p_ground"] for r in out if r["steps"] == L and r["variant"] == v]) for v in VARIANTS]
        print(f"  {L} steps: " + "   ".join(f"{v} {x:.3f}" for v, x in zip(VARIANTS, row)))


if __name__ == "__main__":
    main()
