# Notes on the counterdiabatic term in TNO's `DCQOSolver`

`DCQOSolver` was added to [`tno.quantum.optimization.qubo.solvers`](https://github.com/TNO-Quantum/optimization.qubo.solvers) in version 2.0.3 (12 October 2026). It implements digitized counterdiabatic quantum optimization (Hegade, Chen and Solano, *Phys. Rev. Research* 4, L042030, 2022): the digitized adiabatic circuit of `DAQOSolver`, plus a counterdiabatic (CD) term that should let the evolution follow the ground state with fewer steps.

I wrote these notes while learning TNO's QUBO packages, as a master's student. I compared the CD term with the paper and with exact calculations, and measured its effect with exact simulations of the solver's own circuits (6 to 18 qubits) and with a simulation of IBM Heron hardware noise (6 to 10 qubits). I may have missed design choices that the code makes on purpose; corrections are very welcome.

![DCQO vs DAQO](results/dcqo_vs_daqo.png)

## What I observed

**1. In my runs, `DCQOSolver` with its default settings returns the same distribution as `DAQOSolver`.** Over 480 instance and depth pairs (3 problem families, 6 to 12 qubits, 10 instances each, 2 to 16 steps), the ground-state probability of `DCQOSolver` differs from `DAQOSolver` by at most 0.0008 with the default `cd_layer="Y"` and at most 0.003 with `"YZY"`. The same holds at 14 to 18 qubits (finding 5).

As far as I can tell, the reason is the time unit. Each Trotter step applies the Hamiltonian for one unit of time (`RZ(2 * lambda * h)` is exp(-i 1 lambda h Z)), so with `n_layers` steps the built-in schedules span `n_layers + 1` units. The CD term is scaled by d lambda / dt computed with `end_time = 1000`, which makes it 59 times (16 steps) to 333 times (2 steps) weaker than the schedule actually run. Setting `end_time = n_layers + 1` makes the two consistent. It is possible that `end_time` is meant to be set by the user; if so, a line in the documentation would make that easier to find.

**2. The Y-layer coefficient seems to differ from the paper.** The paper gives

$$\beta_i(t) = \frac{h_i}{2\left[(\lambda-1)^2 + \lambda^2\left(h_i^2 + \sum_j J_{ij}^2\right)\right]}$$

(checked in the paper's LaTeX source on arXiv, `h_i/{2 \left[...\right]}`). `CDLayerY`, as I read it, computes the bracket and multiplies by it. For a single spin the paper's expression equals the exact adiabatic gauge potential (to better than 1e-8, `tests/test_formulas.py`); the shipped expression does not (for h = 1 at lambda = 0.5 it gives 0.25 instead of 1).

**3. The YZY coefficient also seems to differ from the paper, whose closed form is itself exact only up to two spins.** alpha_1 is the first-order nested-commutator coefficient, alpha_1 = -||[H, dH]||^2 / ||[H, [H, dH]]||^2. The paper's R(t) reproduces this exactly for one and two spins, reading its sum over i != j as running over both orders. The constants in the code, as I read them, do not: they keep h_i^2 J_ij^2 but not h_j^2 J_ij^2, and in the last sum they pair every coupling with itself and skip pairs that share an index in the middle (such as J_01 with J_12), where the paper says "i=k or j=l, and equivalently i=l or j=k". For three or more spins the paper's printed R(t) also deviates from the exact value (up to about 40 percent on random instances). The suggested change computes alpha_1 exactly from its definition with Pauli-string algebra, in polynomial time (0.5 s for 20 fully connected qubits).

**4. What the changes do** (exact ground-state probability, 12 qubits, mean of 10 instances; the full table for 6 to 12 qubits is in `results/summary.md`):

| Problem | Steps | DAQO | DCQO shipped (Y) | DCQO-Y adjusted | DCQO-YZY adjusted |
|---|---|---|---|---|---|
| Random QUBOs | 4 | 0.024 | 0.024 | 0.072 | 0.077 |
| Random QUBOs | 16 | 0.286 | 0.286 | 0.356 | 0.353 |
| Weighted Max-Cut | 4 | 0.029 | 0.029 | 0.029 | 0.049 |
| Weighted Max-Cut | 16 | 0.244 | 0.244 | 0.244 | 0.310 |
| TNO portfolio QUBOs | 4 | 0.002 | 0.002 | 0.110 | 0.004 |
| TNO portfolio QUBOs | 16 | 0.006 | 0.006 | 0.579 | 0.007 |

- **Time units** carry most of the YZY gain: with only `end_time` adjusted, YZY improves on the shipped version by a median factor of 1.1 to 2.2 depending on depth and problem.
- **The paper's beta_i** helps most on TNO's portfolio QUBOs: better on every instance (median 6 to 18 times the shipped value). On random QUBOs it is better in 60 percent of cases and worse in 39 percent, compared with fixing the units alone.
- **The exact alpha_1** matters for agreement with the definition more than for performance: compared with fixing the units alone, it changes little and in no consistent direction (on random QUBOs it is more than 1 percent better in 30 percent of cases and worse in 42 percent; on Max-Cut 49 and 47 percent).
- **Why YZY gains much less than Y on the portfolio QUBOs.** After rescaling, most fields in those QUBOs are tiny (on one 12-qubit instance: 1, 0.5, 0.046, 0.023, 0.005, 0.003, and 0 on six qubits) and almost all couplings are near 0. The Y layer gives each qubit its own coefficient, which grows like 1/h_i late in the schedule, exactly where a weakly pulled qubit's ground state turns fastest: at lambda = 0.98 its rotation angles reach 0.5 to 1.9 rad on the weak-field qubits. YZY uses one coefficient alpha_1 shared by all qubits, sized by the strong terms, so the same qubits get rotations below 0.005 rad. YZY still improves on DAQO there (1.6 to 2.5 times at 4 steps), from a much lower base.
- **Max-Cut has no linear Ising fields**, so the default Y layer is empty for it: `DCQOSolver(cd_layer="Y")` is DAQO for Max-Cut-type problems, with or without these adjustments. Only YZY adds anything there.

**5. The pattern holds at 14 to 18 qubits.** Over 300 more instance and depth pairs (10 instances at 14 and 16 qubits, 5 at 18), shipped DCQO still matches DAQO (largest difference 0.0004 with Y, 0.003 with YZY), and the adjustments keep their effect:

- TNO portfolio QUBOs: DCQO-Y adjusted is better on every pair, by a median factor of 40 to 940 over the shipped solver. At 18 qubits and 4 steps the mean ground-state probability is 0.040, against 0.0002 shipped and 0.000004 for a random bitstring.
- Random QUBOs: DCQO-YZY adjusted is better on every pair (median 3.0 to 6.8 times at 2 steps, 4.1 to 5.1 times at 4 steps). DCQO-Y adjusted is better on 63 percent and worse on 37 percent, as at smaller sizes.
- Weighted Max-Cut: DCQO-YZY adjusted is better on 90 percent of pairs, about 2 times at 4 and 8 steps.

![Scaling with qubit count](results/scale.png)

**6. Under hardware noise, the Y adjustment survives and the YZY adjustment mostly does not.** Every circuit was compiled for IBM's 156-qubit Heron r2 device `fake_marrakesh` (its wiring, native gates and a calibration snapshot: median two-qubit error 3.6e-3, readout error 9.5e-3) at Qiskit optimisation level 3 and run on Qiskit Aer with that device's noise model, 4,000 shots, 5 instances per point (`results/noisy.csv`).

- **The Y layer adds no entangling gates**, only one single-qubit rotation per qubit and step, so after compilation the adjusted circuit has the same two-qubit gate count as DAQO (up to one gate of compiler variation). On TNO's portfolio QUBOs, which compile to 2 to 15 two-qubit gates, noise barely changes anything: at 4 steps, DCQO-Y adjusted keeps 92 to 96 percent of its noiseless value and gives 0.35, 0.18 and 0.33 at 6, 8 and 10 qubits, against 0.08, 0.02 and 0.009 for DAQO and shipped DCQO.
- **On random QUBOs** (89 to 1,113 two-qubit gates at 8 and 10 qubits) noise removes much of every solver's probability (DAQO at 4 steps keeps 51 percent of its noiseless value at 8 qubits and 29 percent at 10), but DCQO-Y adjusted stays at or ahead of shipped from 2 steps on (median 1.0 to 2.4 times; at 10 qubits and 4 steps 0.021 against 0.011).
- **The YZY layer doubles the two-qubit gate count** (each Y_iZ_j term needs its own entangling gates), so on random QUBOs and Max-Cut its gain is lost to noise: at 4 and 6 steps it is below DAQO at every size tested (random QUBOs, 8 qubits, 4 steps: 0.039 against 0.054), and only at 2 or 3 steps is it sometimes ahead. Only on the portfolio QUBOs, where couplings are few, does it stay ahead (10 qubits, 4 steps: 0.024 against 0.009).
- **At a single step** the Y adjustment does not help on random QUBOs (median 0.13 to 0.96 times shipped under noise) or on portfolio QUBOs at 6 and 8 qubits (0.70 and 0.79); it pays from 2 steps on.

![Noisy simulation, 8 qubits](results/noisy_8q.png)

**7. A small side effect.** `DAQOSolver.build_quantum_script` and `DCQOSolver.build_quantum_script` divide the caller's `interactions` and `external_fields` arrays in place. `solve` is not affected, because it creates fresh arrays.

**8. QAOA, for comparison.** In my runs, `QAOASolver` with its defaults (random start, Adagrad with learning rate 0.01, 100 steps, QUBO as given) stays close to random guessing on these problems and does not improve with depth: at 8 qubits and 4 layers (5 instances, 2 random starts each) the mean ground-state probability is 0.006 on random QUBOs, 0.024 on Max-Cut and 0.002 on portfolio QUBOs, against 0.004, 0.008 and 0.004 for a random bitstring. Unlike `DAQOSolver` and `DCQOSolver`, it does not divide the QUBO by its largest coefficient, so its angles act on unscaled coefficients (QUBO entries up to 10 here, and of order 10^5 to 10^6 in the portfolio QUBOs) with gamma drawn in [0, 2 pi). Two changes, both possible through the existing arguments, raise it by a factor of about 16 to 46 (16 to 24 for the first, 19 to 46 for the second):

- normalising the QUBO and training with Adam (learning rate 0.05, 200 steps): 0.101, 0.491 and 0.054;
- the same, but starting gamma and beta from DAQO's own schedule (gamma_k = lambda_k, beta_k = 1 - lambda_k), so training starts from the DAQO circuit: 0.298, 0.450 and 0.046.

The first configuration changes the scale and the optimiser together, so this does not say which matters more. Simulated annealing (`SimulatedAnnealingSolver`, 100 reads) finds the optimum in 87 to 100 percent of its reads on these sizes, as expected for 6 and 8 variables. Full table in `results/summary.md`.

![QAOA configurations](results/qaoa_configs.png)

## Suggested changes

In case it is useful, `patch/suggested-changes.patch` shows one way to make these changes to `optimization.qubo.solvers` 2.0.3 (`patch -p1` from the repository root). It is a suggestion for the maintainers to take, adapt or ignore; they may well prefer another approach, such as keeping `end_time` and documenting it. It

- makes `end_time` default to `None`, meaning `n_layers + 1`, and documents it (user schedules given as a 1D array use the same time grid);
- uses the paper's beta_i in `CDLayerY`;
- computes alpha_1 exactly in `CDLayerYZY`;
- stops modifying the input arrays.

`dcqo_fix.py` contains the same changes as switchable subclasses, used by the benchmark. `tests/test_formulas.py` (24 tests) checks the formulas against dense exact calculations, and `tests/check_patch.py` checks that the patched package reproduces `dcqo_fix.py` to 1e-15.

## Method

- **Circuits**: built by the solver itself (`build_quantum_script`), so nothing is re-implemented; the adjusted variants only swap the CD layer class or `end_time`.
- **Evaluation**: exact output distribution on `lightning.qubit` (no shots). A spot check with 2,000 shots through `solve` agrees with the exact values (`checks/shots_spot_check.py`).
- **Noise**: circuits converted to Qiskit by `to_qiskit.py` (checked against PennyLane to 4e-16), compiled for `fake_marrakesh` and sampled with its noise model.
- **Problems**: random dense QUBOs with integer entries in [-10, 10] (the style of the package's own examples); weighted Max-Cut on random 3-regular graphs (weights in [0.5, 1.5]); and QUBOs from [`tno.quantum.problems.portfolio_optimization`](https://github.com/TNO-Quantum/problems.portfolio_optimization) on 3 to 6 randomly chosen assets of its benchmark dataset (2 bits per asset, minimise HHI, maximise ROC, capital growth target 1.55, all weights 1).
- **Metrics**: probability of an optimal bitstring, and (in the CSV) the residual energy (<E> - E_min) / (E_max - E_min).

```
pip install "tno.quantum.optimization.qubo[dqo,qubovert]==1.0.4" tno.quantum.optimization.qubo.solvers==2.0.3 tno.quantum.problems.portfolio_optimization networkx pandas matplotlib tabulate pytest
python -m pytest tests          # formula checks, a few seconds
python bench_dqo.py             # about 2 minutes
python bench_qaoa.py            # about 20 minutes
python bench_dqo.py --large     # 14 to 18 qubits, about 15 minutes
python bench_noisy.py           # Heron noise model, about 90 minutes
python summarize.py && python plots.py
```

`pip install qiskit qiskit-aer qiskit-ibm-runtime` is needed for the noise and hardware scripts. The benchmark was run with Qiskit 2.6.3, Aer 0.17.2 and qiskit-ibm-runtime 0.45.1.

## Running on a real device

`run_hardware.py` builds the same circuits (portfolio QUBOs, 6 qubits, 3 instances, 2 to 4 steps; DAQO, DCQO-Y shipped and DCQO-Y adjusted), compiles them for the chosen device and saves the counts to `results/hardware_<device>.json`. `--target local` runs it on the Heron noise model as a rehearsal; `--target qi` uses Quantum Inspire (`qi login` first) and `--target ibm` uses IBM Quantum with an account saved locally. The rehearsal gives 0.20 to 0.32 for DCQO-Y adjusted against 0.05 to 0.10 for the other two (2 to 4 steps).

## Limits

- Exact simulation stops at 18 qubits and the noise simulation at 10. The noise model is a calibration snapshot of one device and leaves out drift and crosstalk, so real hardware will do worse; no hardware results yet.
- The solvers use first-order Trotter steps of fixed unit length; I kept that design and only made the CD term consistent with it.
- Ground-state probability at a fixed number of steps is one metric among several. I checked the changes against the paper and against exact quantities first, and by performance second.
- The portfolio weights (all 1) are my choice; the package's own workflow sweeps them.
- If `end_time = 1000` is intended for a use I have not considered, the change to the default can be dropped and the documentation updated instead.
- This is a student's reading of the code and the paper, not a review by the authors. Any mistakes are mine.

Thank you to TNO for publishing these packages openly; this was a very good way to learn the methods.

Licence: Apache 2.0, as the TNO package these notes build on.

Pablo González Lázaro, MSc Quantum Information, Sorbonne Université. December 2026.
