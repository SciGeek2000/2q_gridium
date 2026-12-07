# Three-tone X gate on the symmetric ACTIVE Gridium (regime d)

Code: `Simulations/ThreeToneGate/` (`ladder.py`, `pulses.py`, `optimize.py`, `report.py`, `hpc/`).
Tests: `Tests/three_tone_gate_test.py`.
This builds on Emiliano's three-tone ring drive (carriers 2.558 / 2.960 / 5.518 GHz, 306 ns, F = 0.954 at 56 levels).

## Model and conventions
- **Circuit and drive.**
  - Circuit: EJ = 10, EC = 0.5, EL = ELK = 0.2, EJS = 4, ECS = 8, eC = 2.5, eP = 5.5 (GHz), symmetric, protected bias.
  - Stage-1 is solved per parity sector, so every state has exact parity.
  - The drive operator is `grid_phi` (P-odd).
- **The two rings.** The tones close two mirror rings with identical |G| (parity):
  - 0 -> 2 (L) -> 10 (M) -> 1 (H);
  - 1 -> 3 -> 11 -> 0.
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
  - The fast ripples are the off-resonant (counter-rotating and cross-tone) terms that the lab-frame simulation keeps.
- **DRAG+3F T120** passes through a similar ring path but leaves 3.5e-3 behind.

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
