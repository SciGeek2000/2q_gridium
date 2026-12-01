# Grid-state quality along the hardness path (four-mode Gridium)

Code: [`Simulations/StateTracking/grid_quality.py`](../../../Simulations/StateTracking/grid_quality.py)
(see its module docstring for definitions). Regenerate all figures and the table from the JSONs with

```
python -m Simulations.StateTracking.grid_quality collect
```

## Definitions

- Hardness path **A**: (EJ, EL = ELK) = (10, .2), (14, .14), (20, .1), (28, .07), (40, .05), (56, .035) GHz,
  with EJS = 4, ECS = 8 and EC = 0.5 held fixed. Point 0 is paper regime (d).
- Path **B**: same as A, but EJS = 0.4 EJ, so the QPS junction is hardened along with EJ. B point 0 is the same circuit as A point 0.
- Capacitive variants:
  - `s23`: cK = 0, cp = 1e-3 (the Born–Oppenheimer limit of node 4).
  - `device`: eps_K = 2.5, eps_p = 5.5 (paper Table S2).
- Quality is computed from the stabilizers S_phi = exp(-2iθ1)exp(-iθ2) and S_n (θ3 → θ3 + 2π), averaged over the lowest doublet. Squeezing is dB = -10 log10(Δ²) on the square GKP lattice.
- Bias is the symmetric protected point (ng = 0, φext = 0, θext = π). Inversion parity P is exact there.

## Data

| What | Files |
|---|---|
| v2 production runs (parity-sector Stage 1, n1max = ⌈4σ_n1⌉ ≥ 5, nlev = 8) | `fourmode_p{0-5}_{s23,device}_default_v2.json` (path A), `fourmodeB_p{1-5}_{s23,device}_default_v2.json` (path B) |
| v1 runs (plain eigsh, n1max = 4), superseded | `fourmode_p{0-5}_{s23,device}_default.json`, `fourmode_p{0-3}_*_fast.json` |
| n1max / solver attribution at p3 | `convergence/fourmode_p3_{s23,device}_default_n1max4.json`, `convergence/fourmode_p3_s23_default_n1max7.json` |
| Ideal Eq. 2 tier | `ideal_path.json` |
| Summary table (every v2 run, with per-level labels) | `grid_quality_table.json` |
| SLURM logs (time, memory) | `hpc_logs/gq_<job>_<task>.out`. v1: jobs 28298025 and 28301017. v2: 28305730 (A), 28305731 (B), 28309206/7/312 (convergence). |

Each v2 JSON records the following:
- cutoffs and the solver flag;
- `max_PHP_minus_H`, a check that the Hamiltonian commutes with P, which is ≤ 5.5e-13 GHz everywhere;
- levels and parities;
- the S_phi / S_n blocks;
- the lowest 16 Stage-1 levels and their parities;
- the bare θ4 quantum `ho4_MHz`;
- per-state diagnostics in `states`: ⟨n4⟩, the r.m.s. widths of θ2 and θ3, the r.m.s. of n1, ⟨cos φ1⟩, and the Stage-1 weights.

## Claims

### 1. The p5 "mixed doublet" was a numerical artifact (open item 1, resolved)

- Plain shift-invert `eigsh` on Stage 1 does not return a P-closed subspace.
  - Interactive diagnosis at p1 (fast cutoffs; output not archived): a degenerate Stage-1 pair at 16.2 GHz leaks 0.039 out of the parity sector, and the final states 4/5 split to 2738.2 / 2742.2 MHz with |P| ≈ 0.003. The parity-sector solve gives 2740.21 / 2740.21 MHz with P = ∓1.
  - Archived evidence at identical cutoffs is p3 with n1max = 4 (`fourmode_p3_*_default.json` vs `convergence/fourmode_p3_*_default_n1max4.json`):
    - Same dB_x, dB_p and |G01| to all printed digits.
    - The v1 levels with |P| ≈ 0 become clean P = ±1 doublets: s23 1325.5 / 1430.7 → 1378.2 / 1378.2 MHz; device 412.1 / 1437.6 → 1379.0 / 1379.0 MHz.
  - The regression test is [`Tests/stage1_parity_sectors_test.py`](../../../Tests/stage1_parity_sectors_test.py). It checks the parity-sector levels against the plain solve, that |P| = 1, and that the parity-breaking bias is rejected.
- The new option is `Gridium4Mode(stage1_parity_sectors=True)`, implemented in `_stage1_parity_sectors` in [`qchard_gridium_netlist.py`](../../../Circuit_Objs/qchard_gridium_netlist.py). It solves the even and odd sectors separately and refuses to run if PHP ≠ H.
- With the parity-sector solve, every v2 state at every point on both paths has |P| = 1.00 (`parity` in each v2 JSON).
  - The p5 device doublet is now P = (+1, −1) with f01 < 1e-4 MHz, which is below the 4-decimal precision stored in the JSON.
  - In v1 it was |P| = 0.046 with f01 = 2.0 MHz.
- Every v1 excited level with |P| < 0.9 actually has |P| ≤ 0.264. There are 2–4 of them per point from p1 on.
- v2 has no excited level below the lowest parity doublet (986 MHz at p4, 691 MHz at p5). The following v1 "intruders" have no v2 counterpart:
  - p2 s23: 919 MHz
  - p3 device: 412 MHz
  - p4 s23: 914 MHz
  - p5 s23: 602 / 649 MHz
  - p5 device: 377 MHz
- Figure: `grid_quality_attribution.png`, middle and right panels (v1 crosses coloured by |P|).

### 2. dB_x depends on n1max, not on the solver

- At p3 (EJ = 28, σ_n1 ≈ 1.4), the parity-sector solve at n1max = 4 reproduces v1 exactly: s23 dB_x 11.175, device 11.178.
  - n1max = 6 gives dB_x 11.85 (s23) and 11.89 (device).
  - n1max = 7 gives 11.868 (s23).
  - dB_p changes by ≤ 0.01 dB across all of these.
  - Figure: `grid_quality_attribution.png`, left panel. Data: `convergence/` plus the p3 v2 files.
- The v1 phase-squeezing values were therefore under-converged in the θ1 charge, by 0.7 dB at p3 and 1.6 dB at p5. v2 uses n1max = 5, 5, 6, 6, 7, 7 along the path.
- Not directly checked: whether n1max = 7 is converged at p4–p5 (≈ 4.5 σ_n1). The p3 step 6 → 7 changed dB_x by 0.02 dB.

### 3. Four-mode quality along path A (v2)

Source: `grid_quality_summary.png` and `grid_quality_table.json`.

| point | EJ | s23 dB_x / dB_p | device dB_x / dB_p | ideal Eq. 2 (extrap.) dB_x / dB_p |
|---|---|---|---|---|
| 0 | 10 | 9.47 / 8.24 | 9.53 / 7.72 | 14.6 / 8.0 |
| 1 | 14 | 10.25 / 9.03 | 10.31 / 8.52 | 15.4 / 9.1 |
| 2 | 20 | 11.09 / 9.77 | 11.14 / 9.26 | 16.2 / 10.0 |
| 3 | 28 | 11.85 / 10.55 | 11.89 / 10.05 | 16.9 / 10.9 |
| 4 | 40 | 12.67 / 11.29 | 12.70 / 10.78 | 17.7 / 11.7 |
| 5 | 56 | 13.41 / 12.06 | 13.43 / 11.56 | 18.5 / 12.6 |

- **dB_p** tracks the ideal model. s23 is between 0.2 dB above (p0) and 0.51 dB below (p5); device is 0.3–1.0 dB below.
- **dB_x** rises by 0.73–0.84 dB per step, matching the ideal steps of 0.75–0.81 dB, but sits a constant 5.06–5.14 dB below the ideal at every point.
- **The two variants** have the same dB_x to within 0.06 dB. The device capacitances cost about 0.5 dB of dB_p.
- **|⟨0|grid_phi|1⟩|** falls from 0.13–0.15 to about 0.001–0.002, and f01 falls below 1e-4 MHz by p4.

### 4. Hardening the QPS junction (path B) does not close the dB_x gap (open item 2)

Source: `grid_quality_pathB.png` and `fourmodeB_*_v2.json`.

- Raising EJS from 4 to 22.4 localises φ1 = θ1 + θ2 + θ3 much more strongly: |⟨cos φ1⟩| in |0⟩ goes from 0.13 to 0.53. On path A it stays at 0.13.
- dB_x is unchanged: it agrees with path A to within 0.04 dB at every point and in both variants. The φ1 fluctuations are therefore not what limits phase squeezing.
- dB_p gets worse on path B and saturates at about 10.1 dB (s23) and 9.7 dB (device) for p4–p5, compared with 11.3–12.1 and 10.8–11.6 on path A. This is consistent with the smaller phase-slip amplitude ES at larger EJS/ECS.
- |⟨0|grid_phi|1⟩| stays at 0.05–0.07 instead of falling. Path B is strictly worse than path A.
- The ideal curve in this figure is the path-A extrapolation; the Eq. 2 map was not re-anchored for EJS ≠ 4.

### 5. Identity of the low-lying non-doublet modes (open item 3)

Source: `grid_quality_modes.png`, with per-level labels and diagnostics in `grid_quality_table.json`. The rules are in `classify_states`: the r.m.s. widths, ⟨n4⟩ and ⟨cos φ1⟩ of each state are compared with the ground state.

All excited levels up to state 7 come in parity doublets (P = ±1). The splitting is < 2 MHz at p0 and < 0.25 MHz from p1 on. On path A they fall into two families.

**θ3 envelope mode**
- This is the excitation of the slow φ2 envelope (the Eq. 2 "f02" gap).
- The θ3 r.m.s. width grows from 3.7–5.3 (ground) to 5.5–8.9, while the θ2 width stays at 3.2.
- Energies (s23): 2816, 2375, 2017, 1693, 1434, 1201 MHz.
- Successive ratios are 0.843, 0.849, 0.839, 0.847, 0.838. These match √(EL_{k+1}/EL_k) = 0.837, 0.845, 0.837, 0.845, 0.837, so this is a harmonic envelope mode with E ∝ √EL.

**θ2 KITE-loop mode**
- The θ2 r.m.s. width jumps from 3.2 to 9.4, meaning the state is delocalised over many KITE wells.
- Energies (s23): 3915, 2740, 1964, 1378, 986, 691 MHz.
- Successive ratios are 0.700, 0.717, 0.702, 0.716, 0.701. These match ELK_{k+1}/ELK_k = 0.700, 0.714, 0.700, 0.714, 0.700, so E ∝ ELK (linear).
- It is the same on path B (987 / 691 MHz at p4 / p5), so it is independent of EJS.
- It crosses below the θ3 envelope mode at p2 (s23) and at p3 (device). From there on it is the lowest excitation, and so it sets the gap above the code space: 691 MHz at p5.

**θ4 hybridisation (device variant only)**
- With eps_p = 5.5, the bare θ4 quantum drops to 5.3 → 2.2 GHz along the path. In s23 it is 69 → 29 GHz.
- The KITE-loop states acquire ⟨n4⟩ = 0.55–1.18 and the envelope states 0.35–0.55. These are shown as purple rings in the figure.
- In s23, ⟨n4⟩ ≤ 0.09 for every state.
- No bare θ4 or φ1/θ1 (QPS) excitation appears among the 6 lowest excited states at any point.

## Resources

All on one lr7 node with 28 cores, from `hpc_logs`:

| Run | Wall time | Peak RSS |
|---|---|---|
| v2 p5 (Stage-1 dimension 559k) | 2.3–3.2 h | 60.7 GB |
| v2 p4 | 1.2–1.3 h | 31.5 GB |
| v2 p0–p3 | 5–38 min | 3–17 GB |
| p3 convergence, n1max = 4 | 14–15 min | 6.7 GB |
| p3 convergence, n1max = 7 | 46 min | 21 GB |

## Not done / caveats

- Cutoffs for N2/N3/N4/nkeep are scaled from the regime-(d) default (see `scaled_cutoffs`). Only n1max was ladder-checked here, and only at p3.
- The path-B ideal reference uses the path-A Eq. 2 extrapolation.
- The forward/backward adiabatic consistency check and the Seg D (eps) tracking run are still not run.
