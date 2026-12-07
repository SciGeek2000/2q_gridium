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
```
