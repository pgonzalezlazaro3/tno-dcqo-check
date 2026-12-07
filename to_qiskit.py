"""Convert the gate list of a TNO solver circuit (PennyLane) into a Qiskit circuit."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp


def tape_to_qiskit(tape, n: int, measure: bool = True) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for op in tape.operations:
        w = [int(x) for x in op.wires]
        name = op.name
        if name == "Hadamard":
            qc.h(w[0])
        elif name in ("RX", "RY", "RZ"):
            getattr(qc, name.lower())(float(op.parameters[0]), w[0])
        elif name == "CNOT":
            qc.cx(w[0], w[1])
        elif name == "PauliRot":
            word = op.hyperparameters["pauli_word"]  # e.g. "YZ": Y on w[0], Z on w[1]
            label = "".join(reversed(word))          # Qiskit labels are little-endian
            gate = PauliEvolutionGate(SparsePauliOp(label), time=float(op.parameters[0]) / 2)
            qc.append(gate, w)
        else:
            raise ValueError(f"unsupported gate {name}")
    if measure:
        qc.measure_all()
    return qc


def counts_to_probs(counts: dict, n: int) -> np.ndarray:
    """Qiskit bitstrings are little-endian; return probabilities indexed with wire 0 as the
    most significant bit, as in PennyLane and instances.all_energies."""
    p = np.zeros(2**n)
    total = sum(counts.values())
    for key, c in counts.items():
        k = int(key.replace(" ", "")[::-1], 2)
        p[k] += c / total
    return p
