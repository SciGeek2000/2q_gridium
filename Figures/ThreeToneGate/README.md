# Three-tone X gate on the symmetric ACTIVE Gridium (regime d)

Code: `Simulations/ThreeToneGate/` (`ladder.py`, `pulses.py`, `optimize.py`, `report.py`, `hpc/`).
Tests: `Tests/three_tone_gate_test.py`.
This builds on Emiliano's three-tone ring drive (carriers 2.558 / 2.960 / 5.518 GHz, 306 ns, F = 0.954 at 56 levels).

## Model and conventions
- **Circuit and drive.**
  - Circuit: EJ = 10, EC = 0.5, EL = ELK = 0.2, EJS = 4, ECS = 8, eC = 2.5, eP = 5.5 (GHz), symmetric, protected bias.
  - Stage-1 is solved per parity sector, so every state has exact parity.
  - The drive operator is `grid_phi` (P-odd).
- **The "ring" (driven loop).**
  - **States involved.** Six states take part, forming three near-degenerate parity doublets. Energies are from k320:

    | doublet | states (parity) | energy (MHz) | splitting |
    |---|---|---|---|
    | logical | 0 (+), 1 (−) | 0 | 0.116 MHz |
    | first | 2 (−), 3 (+) | 2550.36 | 0.056 MHz |
    | second | 10 (+), 11 (−) | 5496.28 | 0.51 MHz |

  - **Couplings.** `grid_phi` is parity-odd, so it only couples states of opposite parity. Among these six states the strong couplings are:

    | link | \|G\| | driven by |
    |---|---|---|
    | 0–2 and 1–3 | 2.96 | L tone |
    | 2–10 and 3–11 | 1.02 | M tone |
    | 1–10 and 0–11 | 1.23 | H tone |

    The intra-doublet elements (0–1: 0.15, 2–3: 1.18, 10–11: 0.42) are at near-zero frequency and are not resonantly driven.
  - **One loop, two halves.** The two transitions in each pair above differ in frequency by 0.06–0.6 MHz. That is much less than the 10–40 MHz drive Rabi rates, so each tone drives both transitions at once. The driven links therefore form one closed six-state loop (a hexagon):

    0 −L− 2 −M− 10 −H− 1 −L− 3 −M− 11 −H− 0

    The logical states sit at opposite corners.
  - **Terminology.** Throughout this README, "the ring" means the half 0 → 2 → 10 → 1, and "the mirror ring" means the half 1 → 3 → 11 → 0. The two halves are related by the parity symmetry and have identical |G| on corresponding links.
  - **How the gate works.** Starting from |0⟩, population goes out along both halves at once: 0 → 2 → 10 → 1 and 0 → 11 → 3 → 1. The two paths interfere at |1⟩. Starting from |1⟩ is the mirror image. This is why the population plots show 2 and 11 filling first and 3 and 10 later.
  - **Closure condition.** Each half is a three-photon process. Its energy mismatch is f_L + f_M − f_H − f₀₁, about 0.1 MHz on the bare carriers. Going all the way round the loop also accumulates a synthetic loop phase, 2(φ_L + φ_M − φ_H). With the virtual-Z metric, this loop phase together with the closure detuning are the parameters that actually matter.
- **Gauge.** Eigenvector phases are fixed so that G01 is real-positive, and every other state's largest coupling to {0, 1} is real-positive. Without this the X target is ill-defined, and the optimiser stalled at F ≈ 0.80.
- **Fidelity.**
  - Strict: leakage-inclusive average gate fidelity to X = -i sigma_x, F = (Tr M^+M + |Tr X^+M|^2) / 6, with M the 2x2 logical block.
  - The optimiser maximises the virtual-Z version (Z frame updates absorbed).
  - Every reported F is the strict one.
- **Propagation.**
  - Exact lab frame, no RWA. GRAPE gradients are exact; the midpoint step is dt = 0.01 ns.
  - Validation uses CFM4 with dt = 0.005 ns.
  - The RWA engine is used only for seeding. It is wrong by about 3e-3 at these drive strengths.
- **Carriers.** Each spectrum's own bare path transitions are used as carriers, so pulse parameters are detunings relative to calibrated transitions.

## Stage 1: cutoff ladder (`report/ladder_table.md`)
11 rungs were solved on Lawrencium at 80 levels each.
- **nkeep (retained Stage-1 states) is the limiting cutoff.**
  - Going from 160 to 320 moves the carriers by 2-4 MHz.
  - Level errors at 12-40 drop from ~220-360 MHz to ~25-120 MHz.
  - k320 and `best` (n1max 6, N 101, N4 12, nkeep 320) agree to 2-5 MHz on the carriers.
- **The other cutoffs matter less.** N, N4 and n1max beyond `base` change the low spectrum by < 3 MHz. Reducing to N = 61 or n1max = 4 costs 5-15 MHz.
- |G| along the ring (2.96 / 1.02 / 1.23) is stable on every rung.
- **Level truncation.** Use >= 56 levels. Cutting at 40-44 drops a doublet near 11 GHz and gives a coherent ~0.5 % error. From 56 levels up the result is converged to about 1e-3.

## Stage 2: base-rung optimisation (pulses tuned to one spectrum)
- **sin² pulse** with 7 parameters: amplitude, detuning and phase per tone, with the phases defined up to a global one. Seeds come from the ring-model link areas.
- **Results on `base`:** F = 0.9997 at 150 ns, 0.997 at 306 ns (Emiliano's T).
- **These pulses are cutoff-specific.**
  - Re-tested on k120 or `best`, they drop to F ≈ 0.70-0.99.
  - DRAG+Fourier pulses tuned to `base` collapse to ≈ 0.5 on large-nkeep rungs.

## Stage 3: robust objective (job 28413918)
- **Objective:** mean fidelity over 9 samples.
  - Rungs k240, k320 and `best`, at 56 levels.
  - Carrier offsets of 0, a common +0.3 MHz on all tones, and +0.3 MHz on L and M with -0.3 MHz on H.

| pulse | T (ns) | mean F (train) | worst F (train) | max leak |
|---|---|---|---|---|
| sin² | 100 | 0.9908 | 0.9809 | 2.2 % |
| sin² | 150 | 0.9882 | 0.9777 | 3.3 % |
| **sin²** | **200** | **0.9994** | **0.9986** | **0.02 %** |
| sin² | 250 | 0.9989 | 0.9975 | 0.01 % |
| sin² | 306 | 0.9972 | 0.9941 | 0.01 % |
| **DRAG+2 Fourier** | **200** | **0.9995** | **0.9989** | **0.01 %** |
| DRAG+3 Fourier | 100 | 0.9985 | 0.9975 | 0.16 % |
| DRAG+3 Fourier | 120 | 0.9992 | 0.9986 | 0.08 % |

## Stage 4: validation
- **Transfer to all 11 rungs** at 56 levels, without re-optimising (`report/transfer_nlev56.md`).
  - The robust T >= 200 pulses keep F >= 0.991 on every rung, including `fast`, `base`, k120 and N61.
  - The short DRAG+Fourier pulses (T = 100-150) fail on the small-nkeep rungs, with F = 0.26-0.94. They exploit features that only exist in the converged spectrum.
- **CFM4 at 80 levels**, dt = 0.005 (`report/validate_*.txt`):

| pulse | rung | F (0 MHz) | F (+0.5 MHz common) | F (-0.5 MHz common) | leak (0) |
|---|---|---|---|---|---|
| sin² T200 | best | 0.9995 | 0.9992 | 0.959 | 0.02 % |
| sin² T200 | k320 | 0.9997 | 0.9979 | 0.967 | 0.02 % |
| DRAG+2F T200 | best | 0.9995 | 0.9993 | 0.959 | 0.03 % |
| DRAG+2F T200 | k320 | 0.9998 | 0.9983 | 0.966 | 0.02 % |
| sin² T250 | best | 0.9989 | 0.9980 | 0.904 | 0.01 % |
| DRAG+3F T120 | k320 | 0.972 | 0.980 | 0.969 | **3.1 %** |

## Population dynamics (`report/populations_*.png`)
- **What the figures show.** These follow the CPhase-notebook style: P(i -> f)(t) for each logical input, for the states with the largest intermediate population, plus the three drive envelopes.
  - Exact lab-frame CFM4 on `best`, 80 levels, dt = 0.005 ns, eigenbasis populations.
  - Regenerate with `python -m Simulations.ThreeToneGate.report populations --pulses robust_sin2_T200`.
- **robust sin² T200** (F = 0.99955):
  - Up to ~38 % transient population passes through the ring states.
  - Both mirror rings carry population: 2/3 at 2.549 GHz and 10/11 at 5.493 GHz.
  - All of it returns by ~185 ns, leaving 1.6e-4 leakage per input.
  - The fast ripples are explained in the next subsection.
- **DRAG+3F T120** passes through a similar ring path but leaves 3.5e-3 behind.

### Origin of the fast population ripple (`report/ripple_robust_sin2_T200_k320.png`)
Regenerate with `python -m Simulations.ThreeToneGate.report ripple --pulse robust_sin2_T200 --rung k320`, which also writes a `.json`. The analysis:
- propagates the pulse in the lab frame at dt = 0.01 ns;
- subtracts a 10 ns running mean from each P(0 -> k)(t);
- Fourier-transforms what is left.

**Suggested paper text.**
> The populations in Fig. X carry a percent-level ripple on top of the smooth ring transfer. All three tones couple through the same operator, so each tone also drives every allowed transition near its frequency, not only the one it targets. The strongest such crosstalk is the middle tone acting on the first ring link 0↔2 (and its mirror 1↔3). This link has the largest matrix element in the ring, |⟨0|φ̂|2⟩| ≈ 2.96, compared with 1.02 for the 2↔10 link that the middle tone targets. That is why the middle tone needs the largest amplitude (27 MHz peak). The same amplitude drives 0↔2 at g ≈ 40 MHz, detuned by Δ ≈ 396 MHz (g/Δ ≈ 0.1). In the frame of the first tone, this term rotates at the difference of the two drive frequencies, f_M − f_L ≈ 0.373 GHz. The result is a beat of period about 2.7 ns, with a population amplitude of order g/Δ. Smaller lines at the individual tone frequencies, their sums and their differences (about 2.6, 2.9, 5.1, 5.5, 8.1 and 8.5 GHz) come from the counter-rotating terms. The dynamics are computed in the lab frame without the rotating-wave approximation, so these lines appear in the simulation. The ripple follows the pulse envelopes adiabatically and disappears as they ramp to zero. The optimizer was trained on the full lab-frame dynamics, so the gate fidelity already includes all of these terms. Averaged over one beat period, the populations are smooth.

**Numbers behind the text** (robust sin² T200 on k320, 56 levels):

| quantity | value |
|---|---|
| actual tone frequencies f_k + δ_k | L 2.573, M 2.946, H 5.520 GHz |
| δ_L, δ_M, δ_H from the pulse | +22.6, +0.6, +23.5 MHz |
| strongest ripple line in P(0→0), P(0→2), P(0→3) | **0.375 GHz** (= f_M − f_L) |
| fast-part rms in P(0→0), P(0→2), P(0→3) | 0.019, 0.018, 0.020 |
| fast-part rms in P(0→10) | 0.0015 (10/11 is not cross-driven this strongly) |
| \|G\| on 0-2, 2-10, 1-10 | 2.96, 1.02, 1.23 |
| M tone on 0-2: g, Δ, g/Δ | 40.1 MHz, 396 MHz, 0.10 |
| L tone on 0-2 and H tone on 1-10: g/Δ | 0.63 and 0.51 |

The L and H rows have Δ ≈ 23 MHz, the deliberate detuning of the outer tones; that part of the dynamics is intended, not a crosstalk ripple. It shows up as the slow ~0.05 GHz component of the spectrum and in the smooth curves.

**Consequence.** The spacing between the M tone and the 0↔2 transition, about 400 MHz, together with the large |G₀₂|, limits how hard the middle tone can be driven. Shortening the gate scales g_M/Δ up as 1/T. This is the likely reason the T ≤ 120 ns pulses leak more (Stage 4), but it has not been checked directly.

## Tune-up on an asymmetric device (`asym/`, `calib/`, jobs 28565600 and 28566169)
**Question.** Experimentally, the device has an unknown KITE asymmetry (eps_J, eps_LK). Does the symmetric-design pulse work as is, and if not, does a closed-loop optimiser started from it converge to the true optimum?

**Protocol.**
1. Carriers are set to the device's own L/M/H path transitions, as found by spectroscopy.
2. The symmetric robust sin² T200 pulse is sent unchanged ("naive").
3. A gradient-free optimiser climbs the measured virtual-Z fidelity from that starting point, with a budget of 400 evaluations. Model: k320, 56 levels, lab frame, dt = 0.01 ns.

**Strategies compared.**

| name | method | knobs |
|---|---|---|
| `nm5` | Nelder-Mead | 5 physical knobs: 3 amplitudes, common outer detuning δ_L = δ_H, middle detuning δ_M |
| `nm9` | Nelder-Mead | all 9 sin² parameters |
| `spsa9` | SPSA, with 1e-4 Gaussian read-out noise per evaluation | all 9 |
| `grad9` | L-BFGS with exact gradients | all 9 (model-based reference for the true local optimum) |

**Asymmetry keeps the inversion parity of this circuit.**
- `_coeffs` puts eps_J into the two KITE junction energies and eps_LK into the two KITE inductances.
- At the protected bias the Stage-1 Hamiltonian still commutes with the full inversion P: max|PHP − H| = 1e-13 for eps = (0, 0), (0.03, 0) and (0.1, 0.05).
- So the low states stay exact parity eigenstates, with ⟨P⟩ = ±1 for states 0–3 and 10/11 at every point.
  - The doublets are not rotated: the off-diagonal overlap is exactly 0 by parity.
    - Diagonal overlap with the symmetric states at the fit: 0.9999 (0/1), 0.9998 (2/3), 0.9997 (10/11).
    - At (0.1, 0.05): 0.9995, 0.9992 and 0.976. The remaining weight goes to other states of the same parity, not to the doublet partner.
  - |G01| decreases (0.150 → 0.099 at the fit) instead of growing.
  - f01 and the ring closure mismatch stay at 0.114–0.120 MHz.
- **What asymmetry does change:**
  - **Carriers.** At the fit, L −8.9, M +10.5, H +1.6 MHz. eps_LK pushes L and M apart; eps_J moves M and H together (figure, left).
  - **Ring couplings.** At the fit, |G_M| rises by 6 %; |G_L| and |G_H| change by less than 1 %.
- Spectroscopy removes the carrier shifts, so the residual error is mostly the M-link amplitude mismatch. This is a perturbative, few-knob calibration problem.

**Results** (`calib/summary_k320.json`; F is virtual-Z, the strict F is within 1e-5):

| eps_J, eps_LK | naive F | nm5 F (evals to 0.999) | nm9 F (evals) | spsa9 F | grad9 F |
|---|---|---|---|---|---|
| ≤ 3e-3 (either) | 0.99980–0.99989 | 0.99997 (1) | 0.99996 (1) | 0.99988–0.99992 | 0.99998 |
| 0.01, 0 | 0.99972 | 0.99998 (1) | 0.99997 (1) | 0.99991 | 0.99998 |
| 0, 0.01 | 0.99899 | 0.99997 (5) | 0.99993 (9) | 0.99965 | 0.99998 |
| 0.01, 0.01 | 0.99921 | 0.99998 (1) | 0.99994 (1) | 0.99973 | 0.99999 |
| 0.03, 0 | 0.99896 | 0.99998 (2) | 0.99997 (2) | 0.99934 | 0.99998 |
| 0, 0.03 | 0.98631 | 0.99998 (14) | 0.99993 (109) | 0.99875 | 0.99999 |
| **0.0017, 0.033 (device fit)** | **0.98268** | **0.99996 (50)** | 0.99991 (111) | 0.99935 | 0.99999 |
| 0.03, 0.03 | 0.98977 | 0.99998 (35) | 0.99988 (109) | 0.99872 | 0.99999 |
| 0.1, 0.05 | 0.97046 | 0.99961 (70) | 0.99954 (290) | 0.99710 | 0.99978 |

![tune-up summary](calib/tuneup_summary_k320.png)

**What the optimisers change** (grad9 at the device fit): a1_L −2.0, a1_M −2.4, a1_H +5.9 MHz; δ ≈ −0.2 to −0.3 MHz; phases ±0.1 rad.
- The amplitude changes dominate.
- nm5 finds a nearby point with the same pattern: a1_M down by about the 6 % |G_M| increase, and a1_H up.

**Conclusions for the experiment.**
1. **With carriers recalibrated, the naive symmetric pulse stays above 0.999 up to eps ≈ 0.01** on either asymmetry. eps_LK is the more harmful one, through |G_M|.
2. **At the fitted asymmetry the naive pulse gives 0.983.** It needs a tune-up.
3. **A 5-knob Nelder-Mead from the symmetric pulse is the recommended procedure.** It passes 0.999 within 14–70 evaluations and reaches 0.9996–0.99998, within 2e-5 of the exact-gradient optimum (2e-4 at the extreme (0.1, 0.05) point).
   - The landscape around the symmetric pulse is benign: every strategy improves monotonically, and grad9 reaches 0.99978–0.99999 at all 15 points.
4. **The phases do not need tuning.** nm9, which also tunes all three detunings and phases, converges 2–4× slower to a slightly lower F.
5. **SPSA (1e-4 noise, 400 evaluations) is the weakest.** It improves the infidelity but stalls at 0.997–0.9994, with leakage of 1–4e-3. At this budget, a simplex over a few physical knobs is the better choice.

**Caveats.**
- The asymmetry model only enters through `_coeffs` (junction and inductance imbalance at the protected bias), which keeps P. Bias offsets (ng, phi_ext, theta_ext ≠ protected) do break P; see the next section.
- "Measured fidelity" is the exact simulated fidelity: no SPAM, and no decoherence apart from the SPSA read-out noise.
- The asymmetric models use k320. The symmetric pulse was trained on k240/k320/best, so cutoff error is not separated from asymmetry here. The ladder shows k320 vs. best agree to 2–5 MHz on the carriers.

## Tune-up with bias offsets on the symmetric device (`asym/bias_*`, `calib/bias_*`, jobs 28581360, 28581361, 28601877)
**Summary.**
- **Offset charge (ng ≤ 0.01) is harmless.**
- **Flux offsets break the inversion parity,** rotating the device eigenbasis towards |L⟩/|R⟩ already at ~1e-6 (theta_ext) and ~1e-4 (phi_ext) of a period.
  - Scored against X in that rotated eigenbasis, the gate fails and cannot be tuned back (first part below).
  - Scored against X in the symmetric parity basis, the designed logical states (last subsection), the naive pulse tolerates theta_ext ≲ 1.5e-5 and phi_ext ≲ 2e-3. A few-knob tune-up recovers F ≥ 0.9995 over most of the 1 % range.
- **The tight flux requirement then moves to idling** (precession at the bias-induced splitting).

**Question.** Same protocol as above, on the symmetric circuit (eps_J = eps_LK = 0), with the bias moved off the protected point (ng, phi_ext, theta_ext) = (0, 0, π) by up to 1 % of a period:
- ng = f (period 1);
- phi_ext = 2π f (flux in Φ0);
- theta_ext = π + 2π f.

**Scan** (`asym_scan --scan bias`, k320, 15 points):
- Three single-bias sweeps (the other two biases exactly at the protected value), each at f = 1e-4, 1e-3, 3e-3, 1e-2.
- Two combined points with all three biases moved together (3e-3 and 1e-2).
- Carriers are recalibrated to the device and the same four strategies are run (budget 400).

**Bias offsets break the inversion parity P, and the logical doublet is extremely sensitive to that.**
- At the protected point, 0/1 are parity eigenstates split by only f01 = 0.116 MHz (2/3 by 0.056 MHz, 10/11 by 0.51 MHz).
- A P-breaking perturbation couples the two members of each doublet with a matrix element V. The eigenstates then rotate by θ with tan 2θ = 2V/f01, towards the |L⟩/|R⟩-like (left/right-localised) states.
- V can be read off from the f01 growth, since f01 = sqrt(f01_0² + 4V²):

| bias | V per unit f | f01 at f = 1e-4 / 1e-3 / 1e-2 (MHz) | 0/1 rotation at 1e-4 / 1e-3 / 1e-2 |
|---|---|---|---|
| ng | ~0 (charge dispersion is exponentially suppressed) | 0.116 / 0.116 / 0.116 | 0.0° / 0.1° / 0.5° |
| phi_ext | ≈ 0.125 MHz per 1e-3 Φ0 (1.25 MHz at 1e-2) | 0.119 / 0.276 / 2.50 | 6° / 33° / 44° |
| theta_ext | ≈ 2.0 MHz per 1e-3 period (19.9 MHz at 1e-2) | 0.415 / 3.98 / 39.8 | 37° / 44° / 45° |

- **The 2/3 doublet rotates first** (37° already at phi_ext = 1e-4 Φ0), because its splitting is even smaller.
- **Once the rotation saturates at 45°, the ring is cut in two.**
  - In the device eigenbasis the six-state hexagon splits into two disconnected halves, {0, 2, 10} and {1, 3, 11}. For example, at theta_ext = 1e-2, |G_0,2| = 2.96 but |G_0,3| = 0.002 and |G01| = 4e-4.
  - grid_phi then has no path from eigenstate 0 to eigenstate 1. The X gate in the eigenbasis cannot be built from this ring at all.
  - What the pulse still does, the old X in the parity basis, is a relative phase between the new eigenstates.

**Results, coarse scan** (`calib/summary_bias_k320.json`; F is virtual-Z in the device eigenbasis):

| offset | naive F | nm5 | nm9 | spsa9 | grad9 |
|---|---|---|---|---|---|
| ng ≤ 1e-2 | 0.99982 | 0.99997 (1 eval) | 0.99996 | 0.99988–0.99990 | 0.99998 |
| phi_ext 1e-4 | 0.9727 | 0.9751 | 0.9750 | 0.9722 | 0.9760 |
| phi_ext 1e-3 | 0.455 | 0.462 | 0.466 | 0.459 | 0.466 |
| phi_ext ≥ 3e-3 | 0.29–0.35 | 0.34–0.35 | 0.33–0.35 | 0.33–0.35 | 0.34–0.36 |
| theta_ext 1e-4 | 0.381 | 0.390 | 0.395 | 0.386 | 0.399 |
| theta_ext ≥ 1e-3 | 0.18–0.33 | 0.333 | 0.333 | 0.31–0.33 | 0.333 |
| all three, 3e-3 / 1e-2 | 0.20 / 0.29 | 0.333 | 0.333 | 0.32–0.33 | 0.333 |

- F = 1/3 is the value of an identity on the logical block, (Tr M†M + 0)/6 with M = 1. Once the ring is cut, the best any knob setting can do is not drive at all.
- Even the exact-gradient optimum (grad9) gains less than 1 % at every phi_ext or theta_ext point. This is not a pulse-parameter problem that a tune-up can absorb; it is a change of basis.

![bias tune-up summary](calib/tuneup_summary_bias_k320.png)

**Fine scan below 1e-4** (`Simulations/ThreeToneGate/bias_fine.py`, `asym/bias_fine_*.json`).
- For these offsets the Hamiltonian is linear in the bias. So H(f) = H0 + (f/1e-4)(H_1e-4 − H0) and G(f) likewise are rebuilt in the symmetric k320 eigenbasis, from the saved overlaps S = ⟨sym|biased⟩, then diagonalised.
- Check against the exact k320 solves: f01 and |G01| agree to 4 digits at 1e-4, 1e-3 and 3e-3, and to 0.02 % at theta_ext = 3e-3.

Naive F (virtual-Z) of the symmetric pulse:

| f (period) | 0 | 1e-6 | 2e-6 | 5e-6 | 1e-5 | 2e-5 | 3e-5 | 5e-5 | 1e-4 |
|---|---|---|---|---|---|---|---|---|---|
| phi_ext | 0.99982 | 0.99984 | 0.99986 | 0.99986 | 0.99975 | 0.99907 | 0.99777 | 0.99339 | 0.97268 |
| theta_ext | 0.99982 | 0.99869 | 0.99601 | 0.97916 | 0.92680 | 0.78226 | 0.65220 | 0.49741 | 0.38133 |

**Tolerances for the naive pulse, F ≥ 0.999:**
- **phi_ext:** |δphi_ext| ≲ 2e-5 Φ0.
- **theta_ext:** |δtheta_ext| ≲ 1e-6 of a period, i.e. ≲ 6 µrad.
- In both cases the scale is the same: the bias-induced V must stay below ≈ 2 kHz, about 2 % of f01. That is a doublet rotation of ≈ 1°.
  - V = 0.0025 MHz at phi_ext = 2e-5 and 0.002 MHz at theta_ext = 1e-6, from the linear V above.
  - theta_ext is about 16× more sensitive than phi_ext.

**Tune-up on the fine devices** (job 28601877, `asym/bias_fine_tune.json`; nm5 with 400 evaluations, grad9 with L-BFGS for 100 iterations):

| bias, f | naive F | nm5 F (evals to 0.999) | grad9 F |
|---|---|---|---|
| theta_ext 1e-6 | 0.99869 | 0.99928 (120) | 0.99976 |
| theta_ext 2e-6 | 0.99601 | 0.99761 (–) | 0.99856 |
| theta_ext 5e-6 | 0.97916 | 0.98348 (–) | 0.98647 |
| theta_ext 1e-5 | 0.92680 | 0.93511 (–) | 0.94106 |
| theta_ext 2e-5 | 0.78226 | 0.79548 (–) | 0.80506 |
| theta_ext 5e-5 | 0.49741 | 0.51070 (–) | 0.52125 |
| phi_ext 2e-5 | 0.99907 | 0.99945 (1) | 0.99954 |
| phi_ext 3e-5 | 0.99777 | 0.99838 (–) | 0.99855 |
| phi_ext 5e-5 | 0.99339 | 0.99452 (–) | 0.99479 |
| phi_ext 1e-4 | 0.97268 | 0.97507 (–) | 0.97601 |

- Unlike the asymmetry case, **even the exact-gradient optimum removes only a small part of the bias error.**
  - It removes 82 % of the infidelity at theta_ext = 1e-6, but 35 % at 5e-6 and 5 % at 5e-5.
  - For phi_ext it removes 51 % at 2e-5 and 12 % at 1e-4.
  - The F ≥ 0.999 window widens only marginally: theta_ext from ~1e-6 to ~1.5e-6, phi_ext from ~2e-5 to ~2.5e-5.
- **The error is a basis rotation, not a pulse-parameter mismatch.** The doublet rotation (tan 2θ = 2V/f01) enters the gate as a logical error that no amplitude, detuning or phase of the three tones can undo.

### Same offsets, target = X in the symmetric parity basis (`Simulations/ThreeToneGate/bias_parity.py`, `asym/bias_parity_*.json`)
Everything above scores the gate against X in the **biased device's eigenbasis**. Off the protected point that basis is |L⟩/|R⟩-like, so the "X" being asked for is a different logical operator from the symmetric design's.

**Target used here:** X on the symmetric design's own logical states, the protected-point parity eigenstates |0⟩, |1⟩, for every bias.
- The biased Hamiltonian is written in that basis (S diag(E) S†, either exact k320 or linearly interpolated). It is propagated exactly in the lab frame, in its own eigenbasis, with the same engine and gradients as before.
- The final state is mapped back to the parity basis. Carriers are still the device's own path transitions.
- The bias-induced coupling V = ⟨0|H|1⟩ and all other mixing count as error. Virtual-Z frames are allowed in the parity basis; the strict F, with no fitted phases, agrees to 3e-5.
- Check at the protected point: parity-frame F = eigen-frame F = 0.99982.

Naive F (symmetric pulse unchanged) in the parity frame, with the eigen-frame value from the sections above for comparison:

| bias, f | V01 (kHz) | parity-frame F | eigen-frame F |
|---|---|---|---|
| ng 1e-2 | 1.1 | 0.99975 | 0.99982 |
| phi_ext 2e-5 / 1e-4 | 2.5 / 12.5 | 0.99981 / 0.99975 | 0.99907 / 0.97268 |
| phi_ext 1e-3 | 125 | 0.99979 | 0.455 |
| phi_ext 3e-3 / 1e-2 | 375 / 1251 | 0.99476 / 0.66986 | 0.348 / 0.295 |
| theta_ext 1e-6 / 5e-6 | 2.0 / 10 | 0.99986 / 0.99990 | 0.99869 / 0.97916 |
| theta_ext 1e-5 / 2e-5 | 20 / 40 | 0.99972 / 0.99841 | 0.92680 / 0.78226 |
| theta_ext 5e-5 / 1e-4 | 100 / 199 | 0.98510 / 0.93654 | 0.497 / 0.381 |
| theta_ext 1e-3 / 3e-3 / 1e-2 | 1991 / 5973 / 19890 | 0.98144 / 0.68513 / 0.53345 | 0.333 / 0.246 / 0.192 |
| all three, 3e-3 / 1e-2 | 5598 / 18639 | 0.49933 / 0.42609 | 0.20 / 0.29 |

Tune-up in the parity frame (local runs; nm5 with 200 evaluations, grad9 with L-BFGS for 60 iterations):

| bias, f | naive F | nm5 F (evals to 0.999) | grad9 F |
|---|---|---|---|
| theta_ext 2e-5 | 0.99841 | 0.99995 (7) | 0.99994 |
| theta_ext 5e-5 | 0.98510 | 0.99991 (16) | 0.99994 |
| theta_ext 1e-4 | 0.93654 | 0.99995 (23) | 0.99996 |
| theta_ext 1e-3 | 0.98144 | 0.99780 (–) | 0.99960 |
| theta_ext 3e-3 | 0.68513 | 0.94687 (–) | 0.99968 |
| theta_ext 1e-2 | 0.53345 | 0.98513 (–) | 0.99491 |
| phi_ext 3e-3 | 0.99476 | 0.99968 (14) | 0.99998 |
| phi_ext 1e-2 | 0.66986 | 0.99378 (–) | 0.99978 |

**This reverses the eigen-frame conclusion for the gate itself.**
- **Naive pulse at F ≥ 0.999:**
  - theta_ext up to ~1.5e-5 of a period (~15 µΦ0), 15× wider than in the eigen frame;
  - phi_ext up to ~2e-3 Φ0, 100× wider.
- **With the 5-knob Nelder–Mead tune-up:** above 0.9999 in 7–23 evaluations up to theta_ext = 1e-4 and phi_ext = 3e-3.
- **With the exact-gradient tune-up:** at least 0.9995 everywhere except theta_ext = 1e-2 (0.9949). So a few-knob closed loop does recover the gate across most of the 1 % range, as in the asymmetry study.
- **Why the frames differ.** In the parity basis the bias adds V σx, which lies along the target's own axis, plus small shifts of the carriers and couplings. The ring 0 → 2 → 10 → 1 is still intact in the parity basis, because the parity selection rules of grid_phi are only weakly broken. The eigen-frame failure came from asking for X between |L⟩ and |R⟩, a target the parity-odd drive cannot reach.
  - The naive F is not monotonic: theta_ext = 1e-3 scores better than 1e-4. This is consistent with the extra rotation about the target axis, of order 2πV·T, partly wrapping. I have not decomposed it further.
- **At the largest offsets the residual error is leakage** (leakage 3e-3 to 0.6 for the naive pulse), as the carrier and level shifts grow to MHz scale.

**What the parity-frame target does not remove: idling.**
- Between gates, the bias term V σx keeps rotating the parity-basis qubit about X at the frequency of the eigen-frame f01, sqrt(f01_0² + 4V²) (≈ 2V once V ≫ f01_0). At theta_ext = 1e-5 that is 0.123 MHz (vs. 0.116 on the protected point); at theta_ext = 1e-4 it is 0.41 MHz.
- With a static, calibrated offset this is a known frame (the eigen-frame splitting), so it can be tracked.
- With quasi-static flux noise it cannot. It is a dephasing in the |L⟩/|R⟩ direction, with T2* ~ 1/(2π · 2 dV), where dV is the noise-induced spread of V. That is where the flux-noise requirement re-enters. It is a memory/idle error, not a gate-calibration error, and is not quantified here.

**Conclusions for the experiment.**
1. **Offset charge is harmless.** ng up to 0.01 leaves f01, the couplings and the gate unchanged (naive F 0.99982 in the eigen frame, 0.99975 in the parity frame). No retuning is needed.
2. **The required flux accuracy depends on which logical X is wanted.**
   - **X in the biased eigenbasis (|L⟩/|R⟩-like):** theta_ext ≲ 1e-6 and phi_ext ≲ 2e-5 Φ0. A pulse tune-up cannot recover it, because the ring is cut in that basis.
   - **X in the symmetric parity basis (the designed logical states):** theta_ext ≲ 1.5e-5 and phi_ext ≲ 2e-3 Φ0 for the naive pulse.
     - A 5-knob closed-loop tune-up extends this to theta_ext ≈ 1e-4 and phi_ext ≈ 3e-3, at F ≥ 0.9999.
     - The exact-gradient optimum extends it to theta_ext ≈ 3e-3 and phi_ext ≈ 1e-2.
   - For the gate, the parity basis is the natural choice: it is where the drive acts and where the design trained.
3. **The tight flux requirement moves to idling.** In the parity basis, a bias offset makes the qubit precess about X at the eigen-frame f01. Static offsets can be frame-tracked, but low-frequency flux noise on theta_ext dephases the qubit at a rate set by the spread of V, about 2 kHz per µΦ0. This needs an idle/T2* study with a flux-noise model.
4. **This is the flip side of the protection.** The tiny f01 that protects the logical states also means that any P-breaking bias quickly dominates the idle Hamiltonian. KITE asymmetry keeps P, which is why it was benign in the previous section.

**Caveats.**
- The parity-frame tune-ups were run locally with smaller budgets (nm5 200, grad9 60 iterations) than the eigen-frame runs (400 / 100). Points below 1e-4 use the linear interpolation; points from 1e-3 up use exact k320 solves.
- **Virtual Z with a near-degenerate doublet.**
  - A virtual Z does not need a large f01. It is a software shift of the phase of later drives. Here the 0↔1 coupling is synthesised by the three-tone loop, so its phase is set by the loop phase φ_L + φ_M − φ_H, which can be shifted freely at any f01.
  - What f01 sets is the idle frame. The logical frame must advance at f01: 116 kHz on the sweet spot, which is 8° over T = 200 ns, and up to 40 MHz off it. That is ordinary frame tracking and is already included in the lab-frame propagation.
  - In practice the freedom is unused. In every asymmetry and bias run, naive or tuned, the strict F (no fitted phases) is within 4e-5 (naive) and 1.6e-4 (tuned) of the virtual-Z F. The conclusions are the same with either metric.
- Flux noise is not modelled here. A static offset of 1e-6 period on theta_ext is a calibration requirement, not a noise spectrum. For 1/f flux noise during idling, see the fast-flux section below.
- k320 only; same model and noise caveats as in the previous section.

## Fast-flux control: flux-pulse X gate and idle dynamical decoupling (`flux/`, `Simulations/ThreeToneGate/flux_control.py`)

![flux control](flux/flux_control.png)

**Model.**
- theta_ext only enters the EJ2 KITE term and phi_ext only the EJS term. So, in any fixed basis, H(d) = H0 + Σ_b [(cos d_b − 1) Bc_b + sin d_b Bs_b] holds exactly, with d_b = 2π × (offset in periods).
- Bc and Bs were fitted per loop from the four single-bias k320 points, in the gauged symmetric parity basis at 56 levels (`flux/fit_check.json`).
  - Fit residual: ≤ 7.5e-6 GHz, on a 12×12 block whose entries are up to 0.18 GHz.
  - Additivity check on the combined points p13 and p14 (both loops plus ng):
    - Levels are predicted to within 0.016 MHz.
    - f01 is 11.19705 MHz predicted vs 11.19705 MHz exact.
    - V01 is 5597.87 kHz predicted vs 5597.86 kHz exact.
- **Effective doublet** (polar projection, polynomial fit error 2e-14 GHz): h = (f01/2) σz + hx σx, with hy = 0.
  - theta_ext: dhx/dd = 316.9 MHz/rad, i.e. 1.99 MHz per 1e-3 period.
  - phi_ext: dhx/dd = −19.9 MHz/rad.
  - **Both loops couple purely along σx.** That is the three-tone gate's own X axis.

**Flux-pulse X gate** (theta_ext flat-top erf pulse, full 56-level propagation, frame of H0, width calibrated to π; `flux/flux_pulse_scan.json`, σ = 0.5 ns rise):

| amplitude (period) | T (ns) | F strict | F_vz | leakage | F_vz at +1 % amplitude |
|---|---|---|---|---|---|
| 1e-3 | 128.5 | 0.99796 | 0.99943 | 8e-11 | 0.99928 |
| 2e-3 | 65.8 | 0.99947 | 0.99986 | 2e-10 | 0.99970 |
| 3e-3 | 44.9 | 0.99976 | 0.99994 | 2e-9 | 0.99977 |
| 5e-3 | 28.1 | 0.99991 | 0.99998 | 3e-9 | 0.99981 |
| 1e-2 | 15.6 | 0.99997 | 0.999994 | 1e-8 | 0.99983 |

- Compared with the three-tone gate, the flux-pulse X is 3–13× faster.
- Its leakage is about 1e-8 rather than 2e-4. The pulse only mixes the doublet, and the next level is GHz away.
- The rise time (0.25–2 ns) barely matters.
- The remaining infidelity (about 1/T) is precession at f01 during the pulse, which is a Z-type phase.
- Amplitude calibration is the main knob. A 1 % amplitude error costs about 1.6e-4, because the error is in the rotation angle.

**Idle dephasing from 1/f flux noise.**
- Noise model:
  - S(f) = A²/f, single-sided, independent per loop.
  - The quasi-static part is down to 0.01 Hz.
  - Gaussian traces, 200 realisations, dt = 10 ns.
- Pulses are instantaneous and ideal.
- Metric: average idle gate fidelity against the noise-free sequence with the same static offset (`flux/dd_scan.json`).
- **Golden-rule parity-flip T1** from theta noise at f01 = 116 kHz: 744 / 119 / 30 µs for A = 1 / 2.5 / 5 µΦ0/√Hz.

| scheme, A = 1 µΦ0/√Hz | 6 µs | 21 µs | 80 µs | 300 µs |
|---|---|---|---|---|
| free | 0.990 | 0.974 | 0.891 | 0.684 |
| Hahn (one X) | 0.965 | 0.965 | 0.946 | 0.819 |
| X-CPMG, τ = 1/f01 (sync1) | – | 0.987 (17 µs) | 0.946 | 0.816 |
| X-CPMG, τ = 250 ns | 0.946 | 0.698 | 0.512 | 0.456 |
| XY-4, τ = 1000 ns | 0.998 | 0.996 | 0.983 | 0.945 |
| XY-4, τ = 500 ns | 0.9994 | 0.998 | 0.992 | 0.973 |
| XY-4, τ = 250 ns | 0.9998 | 0.9990 | 0.9967 | 0.987 |

- With XY-4 at τ = 250 ns:
  - A = 2.5 µΦ0/√Hz gives 0.9986 / 0.994 / 0.980 at 6 / 21 / 80 µs.
  - A = 5 µΦ0/√Hz gives 0.995 / 0.977 / 0.925.
- **Static offsets** on theta_ext of 1e-5 and 3e-5, frame-tracked, leave XY-4 unchanged. They make free evolution and Hahn markedly worse. A static hx makes the precession rate first-order sensitive to δhx; without it, the sensitivity is second order, suppressed by f01.

**Why X-only decoupling fails.**
- The noise is V(t) σx, and a π pulse about X commutes with it. So X-CPMG trains cannot refocus it, whether synchronous (τ = n/f01) or fast.
- For τ ≪ 1/f01 they are worse than free evolution. They average away the (f01/2) σz term, which otherwise suppresses slow σx noise to second order.
- Decoupling σx noise needs pulses about an orthogonal axis. XY-4 uses Y from the three-tone gate with its loop phase shifted by 90°. A Z rotation from free precession at f01 would take ~4 µs per π, which is too slow.
- The fast flux line only gives X. It cannot give Y, because both loops couple along σx.

**Caveats (important for the DD numbers).**
- **Pulses in the DD simulation are instantaneous and perfect.**
  - XY-4 at τ = 250 ns needs a Y pulse every 500 ns. The three-tone gate takes 200 ns, with error about 5e-4 and leakage about 2e-4.
  - At that pulse rate the accumulated Y error (~40 Y pulses in 21 µs, i.e. ~2e-2) exceeds the decoupling gain.
  - So **useful DD here requires a fast, low-error Y.** Options:
    - (i) a faster or shorter three-tone Y;
    - (ii) composite or robust sequences (XY-8, KDD), which tolerate pulse errors;
    - (iii) staying idle for short times only, which needs flux noise ≲ 1 µΦ0/√Hz.
  - This is the next study.
- Gaussian 1/f noise is used, with no telegraph or TLS noise. The loops are uncorrelated. Only k320 at 56 levels is modelled. Charge noise is negligible (|V01| ≈ 1 kHz at ng = 0.01).

**Other mitigation ideas: quick 2×2 estimates** (`Simulations/ThreeToneGate/dephasing_ideas.py`, `flux/dephasing_ideas.json`)
- Setup: same noise realisations; idle F at 6 / 21 / 99 µs.
- **The theta loop dominates.** The phi contribution is (19.9/316.9)² ≈ 0.4 % of the dephasing.
- **Free evolution** at A = 1 µΦ0/√Hz: 0.9887 / 0.9695 / 0.846.

| idea | A = 1 µΦ0/√Hz | A = 2.5 µΦ0/√Hz |
|---|---|---|
| free evolution | 0.9887 / 0.9695 / 0.846 | 0.930 / 0.798 / 0.580 |
| larger f01, ×3 (design) | 0.9986 / 0.9943 / 0.963 | 0.987 / 0.936 / 0.722 |
| larger f01, ×10 | 0.9997 / 0.9988 / 0.9934 | 0.9976 / 0.988 / 0.906 |
| larger f01, ×30 | 0.99992 / 0.99968 / 0.9982 | 0.9994 / 0.9975 / 0.979 |
| continuous resonant Y drive, 2.5 MHz | 0.9929 / 0.9837 / 0.964 | 0.958 / 0.909 / 0.827 |
| remove quasi-static noise (< 1/T) by tracking or feed-forward | 0.9963 / 0.9892 / 0.952 | 0.977 / 0.933 / 0.722 |
| tracking + Y drive | 0.9982 / 0.9940 / 0.975 | 0.989 / 0.964 / 0.871 |

- **Increasing f01 is the strongest lever.**
  - σx noise shifts the splitting only to second order, δf ≈ 2(g δ)²/f01, so the idle error falls roughly as 1/f01².
  - The flux-flip T1 also improves, because S(f01) ∝ 1/f01.
  - f01 ×10 (1.2 MHz) gives the same result as ideal XY-4 at 250 ns.
  - Cost: a weaker protection ratio. That trade-off still needs to be checked against the other decay channels.
- **A continuous Y drive** (spin locking) helps 1.5–2× and saturates with drive strength. It is limited by noise near f01. It needs no pulse timing, but the drive itself has noise and leaks.
- **Tracking slow drift** (Ramsey-type estimation between shots, then feed-forward on the fast flux line) helps about 3× at short times. Noise above 1/T remains.

## Conclusions
1. **Recommended pulse:** robust sin² at T = 200 ns (`pulses/robust_sin2_T200.json`).
   - It reaches F = 0.9995 on the converged spectrum at 80 levels, with leakage 2e-4.
   - That is 1.5x faster than Emiliano's 306 ns, and the error drops from 4.6 % to 0.05 %.
   - It has only 7 parameters and transfers to every cutoff rung.
2. **DRAG+Fourier** does not improve on sin² at T >= 200. At T <= 150 it reaches higher training F, but it over-fits: it fails on other rungs and leaks 3 % at 80 levels. The level truncation and the nkeep cutoff are the limiting model uncertainties, not the pulse basis.
3. **Carrier calibration is the practical limit.**
   - Robustness is asymmetric. +0.5 MHz costs < 0.2 %, but -0.5 MHz common (outside the trained ±0.3 MHz) costs about 4 %.
   - Carriers need sub-0.3 MHz calibration. Alternatively, retrain with ±0.5 MHz offsets, accepting a modest loss in nominal F.
4. **Not included:** decoherence, flux and charge noise, and the asymmetric device. Those are the next steps, and the robust objective extends to them directly (add samples).

## Reproduce
```
sbatch --account=pc_cos2phi --array=0-10 Simulations/ThreeToneGate/hpc/ladder_array.sbatch
TABLE=Simulations/ThreeToneGate/hpc/tables/stage3_robust.txt sbatch --account=pc_cos2phi --array=0-11 \
    --cpus-per-task=9 --mem=24G --export=ALL Simulations/ThreeToneGate/hpc/opt_array.sbatch
python -m Simulations.ThreeToneGate.report ladder
python -m Simulations.ThreeToneGate.report tscan --prefix robust_sin2_T,robust_rich2_T,robust_rich3_T
python -m Simulations.ThreeToneGate.report transfer --pulses robust_sin2_T200,... --nlev 56
python -m Simulations.ThreeToneGate.optimize validate --rungs best,k320 --nlev 80 --offsets 0,0.5,-0.5 \
    --pulse Figures/ThreeToneGate/pulses/robust_sin2_T200.json
# tune-up studies (SCAN=asym or bias)
sbatch --account=pc_cos2phi --array=0-14 --export=ALL,SCAN=bias Simulations/ThreeToneGate/hpc/asym_array.sbatch
sbatch --account=pc_cos2phi --array=0-59 --export=ALL,SCAN=bias Simulations/ThreeToneGate/hpc/calib_array.sbatch
python -m Simulations.ThreeToneGate.asym_scan collect --scan bias
python -m Simulations.ThreeToneGate.calibrate collect --scan bias
python -m Simulations.ThreeToneGate.calibrate plot --scan bias --focus 5
python -m Simulations.ThreeToneGate.bias_fine check
python -m Simulations.ThreeToneGate.bias_fine scan --bias dtheta     # and dphi
sbatch --account=pc_cos2phi --array=0-9 Simulations/ThreeToneGate/hpc/bias_fine_array.sbatch
python -m Simulations.ThreeToneGate.bias_fine collect
python -m Simulations.ThreeToneGate.bias_parity check     # parity-basis target
python -m Simulations.ThreeToneGate.bias_parity naive
python -m Simulations.ThreeToneGate.bias_parity tune --idx 0   # 0-7
python -m Simulations.ThreeToneGate.bias_parity collect
# fast-flux control
python -m Simulations.ThreeToneGate.flux_control fit
python -m Simulations.ThreeToneGate.flux_control pulse
python -m Simulations.ThreeToneGate.flux_control dd
python -m Simulations.ThreeToneGate.flux_control plot
```
