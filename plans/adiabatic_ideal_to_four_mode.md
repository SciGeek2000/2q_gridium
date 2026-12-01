# Adiabatic state tracking: ideal Gridium to four-mode Gridium4Mode

## Status (2026-11-13): implemented, B+C run done

Run: `python -m Simulations.StateTracking.run_ideal_to_four_mode --segments B C --cutoffs track --ntrack 12 --nsolve 18 --steps 8 --tag BC_track`.
Outputs are `Figures/StateTracking/ideal_to_four_mode_tracking_BC_track.{png,json}`, about 50 min in total.

What changed from the plan below:
- **The J1 metric is conditional on phi1.** The paper's reduction (SI Note 4) gives E2J cos 2(phi2 - phi1) with phi1 quasi-static. Tracing over phi1 washes the comb out of the phi2 marginal, giving a smooth envelope and F ≈ 0. The junction therefore projects onto ideal eigenstates of the phi1-shifted comb at each phi1, then integrates. The joint (phi1, phi2) density shows a comb that is sheared by phi1.
- **Ideal parameters come from paper Table S1 (d)**, [E2J, ES, EC, EL] = [9.89, 3.75, 0.21, 0.11], used as-is. The optional EC/EL refit (`--fit`) matches levels 2-5 to 0.2 MHz, but it forces the 4/5 doublet onto an ideal GKP doublet, which is wrong (see the next point). No closed-form BO expressions exist in the SI. Convention: IdealGridium.E_L = 2 * EL(paper).
- **Ancestry is not one-to-one.** Several four-mode doublets have the same phi2 content as the ideal ground doublet (4/5 and 8/9). They are the GKP ground state with an excitation in phi1/phi3/theta4 ("+ env").

Results (track cutoffs: N=51, L 18/22, N4=6, nkeep=120):
- **J1** (S23 limit, F summed over each doublet):
  - 4m 0/1 is ideal 0/1 (0.83).
  - 4m 2/3 is ideal 2/3, the first GKP excitation (0.51).
  - 4m 4/5 is ideal 0/1 + env (0.83).
  - 4m 6/7 is ideal 6/7 (0.25, weak).
  - 4m 8/9 is ideal 0/1 + env (0.63).
  - 4m 10/11 is ideal 2/3, mixed.
- **Seg B** (1/eps_K from 0 to 0.4): adaptive refinement around lambda ≈ 0.2-0.25, where an avoided crossing near 5.6-6.2 GHz sits between same-parity levels 6/7 and 8/9 and the +env branch. The minimum accepted overlap is 0.90.
- **Seg C** (1/eps_p from 1e-3 to 1/5.5): smooth. The minimum overlap is 0.91 at the first step (theta4 width change), and ≥ 0.96 elsewhere. Tracked labels 4 and 5 swap energy order inside their doublet (true parity crossing).
- **ACTIVE end point**: f = 0, 0.22, 2563, 2563, 3982, 3982, 5007, 5009, 5089, 5089, 5525, 5526 MHz.
  - |<0|grid_phi|1>| = 0.125 at the S23 limit, then 0.126 after B, then 0.150 after C. The parasitic node-4 capacitance is what raises the direct logical element.
- **Pathway implication**:
  - The ACTIVE 0->2->10->1 path runs through 10/11, which descend from ideal 2/3, i.e. a GKP excitation.
  - 0->2->3->1 stays in the first GKP-excited doublet.
  - 4/5 and 8/9 are not GKP levels.

## Goal
Show which ideal one-mode Gridium state each low four-mode eigenstate at the ACTIVE point comes from. The ACTIVE point is paper regime d with eps_K=2.5, eps_p=5.5 and symmetric junctions. It is defined in [`ACTIVE_PHYSICS`](../Simulations/Rabi_3Photon/gridium_params.py).

The output is a labelled spectrum versus a path parameter, plus overlap and confidence data at every step. This tells us which four-mode states are the descendants of ideal |0_L>, |1_L> and the ideal excited states. It also shows where along the path the GKP character, and the small <0|grid_phi|1>, is lost.

## Core problem
The ideal model [`IdealGridium._hamiltonian_lc()`](../Circuit_Objs/qchard_idealgridium.py:201) is not a finite-parameter point of [`Gridium4Mode`](../Circuit_Objs/qchard_gridium_netlist.py:316). It is the Born-Oppenheimer limit EJ, ECS -> infinity of S23, and S23 is itself a limit of the four-mode netlist. The two models also use different Hilbert spaces: an LC Fock basis for the ideal model, versus theta1 charge x theta2/theta3 grids x theta4 oscillator. So one homotopy H(lambda) in a single basis cannot be done cleanly.

## Chosen architecture: continuous segments joined by physical junctions

```mermaid
flowchart LR
    I[Ideal 1-mode at effective params] -->|J1 reduced-phase fidelity| A[4-mode S23 limit: cK=0, cp tiny]
    A -->|Seg B: sweep cK 0 to 1/2.5| B[4-mode, cross cap on]
    B -->|Seg C: sweep cp to 1/5.5| C[ACTIVE point, symmetric]
    C -->|Seg D optional: eps 0 to 0.10/0.05| D[asymmetric]
    A -.validation.-> S[SymmetricThreeModeGridium S23]
    I0[Deep-BO 4-mode, larger EJ] -.optional Seg A0: EJ down to 10.-> A
```

### Segments inside one model: overlap tracking
- Seg B and Seg C stay inside `Gridium4Mode` and sweep the capacitances `cK = 1/eC` and `cp = 1/eP`. `cK = 0` is exact (`eC = inf`). `cp` cannot be 0 because the node-4 capacitance matrix becomes singular, so the sweep starts at `cp_min` (for example 1/200). At that value theta4 is fast and stays in its ground state, which is the S23 limit (it eliminates node 4 into E'L).
- Seg D is optional and sweeps eps from 0 to the legacy asymmetry. Parity is still exact (shown earlier), so labels stay well defined.
- Tracking uses raw full-space vectors (Stage1 V times Stage2 W, as in [`reconstruct_raw_final_states()`](../Simulations/Rabi_3Photon/run_four_mode_spatial71_reference.py:947)). Overlap is taken between consecutive lambda steps on fixed grids (same N, L, so no interpolation is needed).
- Assignment is Hungarian on |overlap|, applied within each parity sector. P is exact along the whole symmetric path, so states of opposite parity may truly cross, while states of the same parity only avoid each other. This settles the near-degenerate doublets (for example 4,5 split by about 8 kHz) without ambiguity.
- Adaptive refinement: if the assigned overlap is below 0.95, or the competitor ratio is above 0.5, the step is bisected, down to a minimum step. Confidence rows reuse [`assignment_confidence_diagnostics()`](../Simulations/Rabi_3Photon/run_four_mode_spatial71_reference.py:972), imported only; the frozen runner is not modified.
- Phase and gauge: the sign of each vector is fixed by making the overlap with the previous step real and positive. This also gives smooth matrix-element curves.

### Junction J1: ideal to four-mode, using the reduced global-phase state
- Common coordinate: the global phase phi2 = theta3 + theta2/2 (S24), which is exactly `grid_phi`. The ideal model's phi corresponds to it. The bias maps between the conventions: ideal phi_ext=pi corresponds to the four-mode phi_ext=0, theta_ext=pi convention. This must be checked numerically.
- Four-mode side: change variables (theta2, theta3) -> (theta2, phi2). The Jacobian is 1. Then partial-trace over n1, theta2 and theta4 to get rho(phi2, phi2') on a uniform phi2 grid, interpolating theta3 = phi2 - theta2/2.
- Ideal side: evaluate the LC-basis eigenvectors as wavefunctions psi(phi) on the same grid, using Hermite functions with the [`_phi_lc()`](../Circuit_Objs/qchard_idealgridium.py:181) scale.
- Metrics:
  - The reduced fidelity F_ij = <psi_i|rho_j|psi_i>.
  - The diagonal-only Bhattacharyya overlap of |psi|^2. This is basis-choice independent, whereas the off-diagonal rho depends on which complementary coordinates are held fixed.
  - Parity agreement.
- Assignment is Hungarian on the parity-respecting score matrix. The full matrix is reported, not only the matched pairs.

### Effective ideal parameters
- Preferred: use the paper's BO/S23 effective expressions for E_2J, E_s, E_L, E_C, if the SI gives closed forms.
- Fallback: fit (E_L, E_C, E_s, E_2J) of `IdealGridium` to the four-mode S23-limit low spectrum (the first 8 to 10 transitions, with parity-labelled matching).
- Both can be reported. A poor J1 fidelity at regime d is a physics result (the regime is not yet deep-grid), not a bug. Optional Seg A0 tests this by starting from a deeper EJ in the S23 limit and sweeping down to EJ=10.

### Validation
- At the S23-limit point, compare the four-mode spectrum with [`SymmetricThreeModeGridium`](../Circuit_Objs/qchard_gridium3.py:51) at regime d. This also checks which of the S23/S26 factor-of-2 conventions for E'L the netlist reproduces.
- The track must give the same labels whether the sweep runs forward or backward.
- Cutoff check: rerun with `ACTIVE_CUTOFFS_CHECK` at the endpoints and junction only.

## Code layout
- [`Circuit_Objs/qchard_gridium_netlist.py`](../Circuit_Objs/qchard_gridium_netlist.py): add an opt-in `keep_states=False`. When it is True, store Stage-1 `V`, Stage-2 `W`, the grids and the projected parity. This is backward compatible, and the default path is unchanged.
- New package `Simulations/StateTracking/`:
  - `tracking_core.py`: generic `track_path(solver, lambdas, nstates, parity_fn)` with adaptive bisection, a per-parity-sector Hungarian, sign fixing and confidence rows.
  - `four_mode_states.py`: wrapper returning energies, raw vectors, parity and grid_phi for a parameter dict; handles `cK`/`cp` in place of `eC`/`eP`.
  - `reduced_phase.py`: four-mode to rho(phi2) and ideal to psi(phi); fidelity and Bhattacharyya matrices.
  - `ideal_effective.py`: paper-formula mapping plus spectral-fit fallback.
  - `run_ideal_to_four_mode.py`: CLI `--segments A0 B C D --cutoffs fast|default|check --nstates 12`. Writes JSON and figures to `Figures/StateTracking/`.
- Tests in `Tests/state_tracking_test.py`:
  - Synthetic 2-level avoided crossing.
  - Parity-sector crossing that is allowed.
  - A reduced-phase round trip on a product state.
  - The `keep_states` default leaves energies unchanged.

## Figures
1. Labelled spectrum versus the concatenated path coordinate, with segments shaded and colours set by the ideal ancestor.
2. Minimum assigned overlap per step and the refinement points.
3. The J1 fidelity matrix as a heatmap.
4. |<0|grid_phi|1>|, f01, and the two collision-free path scores along the path.
5. phi2 marginals of the tracked |0_L>, |1_L> at the junction, the midpoint and the ACTIVE point.
