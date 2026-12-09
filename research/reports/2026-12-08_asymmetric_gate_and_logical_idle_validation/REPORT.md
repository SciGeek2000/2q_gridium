# Gridium · December 8 asymmetric gate and logical idle validation

**Research block December 8, 2026 · Closeout December 9, 2026**

## 1. Executive summary

Independent lab-frame propagation of the frozen fitted-device nm5 pulse gave a strict fidelity of **0.9998746442970406** on the k320/80 finite model, versus **0.979300135186** for the spectroscopy-calibrated baseline. This removed **99.39%** of baseline infidelity. Halving the CFM4 timestep changed the nm5 fidelity by **−2.77 × 10⁻⁹**. Adding final states 56–79 at fixed integrator and timestep changed it by **−6.9957 × 10⁻⁵**, driven mainly by incomplete logical transfer. All four independent runs used the same already-saved fitted-device eigensystem.

A separate protected-idle analysis authenticated a **116.4474 kHz** logical splitting and found theta approximately **15.92 times** more sensitive than phi in transverse coupling per unit flux. At 10 µs, the **0.9999** conditional RMS theta budget was **0.71469 millionths of a flux period** at protection and **0.27043 millionths** at an illustrative static mean of 10 millionths. These budgets describe a one-axis quasi-static model. The first nominal revival suppresses the quadratic transverse error and retains a splitting-induced fourth-order term.

The fast-flux audit reproduced the saved model’s small-offset logical coupling magnitudes and found substantial energy-origin dependence in nonlogical couplings. The **15.557 ns** theta pulse remains frozen and unexecuted. The protected p00-to-p09 phase bridge, the direct common-reference theta operators and the calibrated theta-noise record remain outstanding. [Evidence inventory and reproduction](REPRODUCE.md)

## 2. Research objectives

The work tested three distinct questions: whether the fitted-device gate passes the strict 0.999 criterion at 80 levels, how parity-basis and energy-origin choices affect numerical interpretation, and which logical-idle errors follow from the supported effective Hamiltonian. It used saved spectra and operators, four bounded driven calculations, static matrix diagnostics and conditional noise analysis. The work did not create new physical circuit points, optimize pulses or submit jobs.

## 3. Upstream developments and provenance

| Tasks | Authenticated research checkpoint | Evidence scope |
|---|---|---|
| DEC08-A through D | `81dc1b3dd49d6e160dff54be83a239324c45f5d9` | Saved asymmetric study, then four independent fitted-device replays |
| DEC08-E through H | `7ef468165417dcb344df60da7fe719d37dc4d124` | Saved parity-basis bias study, phase authentication, static idle and quasi-static budgets |
| DEC08-I and J | `34dd44935b3b60cfd6e6725f49f3e3eb4a20eb2a` | Saved fast-flux and mitigation audit, then direct-operator availability check |

DEC08-D also checked incoming `e71f0b5a144fc4c3424919354a3800f1586725ba` and verified that the fitted point-11 arrays, nm5 pulse and CFM4 kernel were unchanged. The parity study followed at `7ef4681`. Thomas’s fast-flux and mitigation work landed at `244a9c840095403c6418bc69e9d600abceea7836` and `34dd449`. The December 5 publication `ad61d6c35230aad75a2851dcc7ed427f79f0c895` remains an ancestor. Every December 8 package passed its historical checksum manifest. Git blob IDs and byte hashes bind the tracked inputs to their research commits. [Source and result manifest](evidence/provenance.json) · [Thomas’s three-tone results](../../../Figures/ThreeToneGate/README.md)

### DEC08-A · Saved asymmetric tune-ups

The saved study contains **15 authenticated k320/80 model packages** and **60 optimizer strategy records**. The calibration endpoints use the leading 56 levels and midpoint propagation at **0.01 ns**. The baseline holds the envelope and detunings relative to each model’s measured spectral path, so its absolute carrier frequencies vary across devices. The run materials support a spectroscopy-calibrated baseline. Identical absolute waveforms across all points were outside that test.

| Saved strategy | Strict passes at F ≥ 0.999 | Virtual-Z passes |
|---|---:|---:|
| Spectroscopy-calibrated baseline | 9/15 | 9/15 |
| nm5 | 15/15 | 15/15 |
| nm9 | 15/15 | 15/15 |
| spsa9 | 12/15 | 12/15 |
| grad9 | 15/15 | 15/15 |

The five-parameter search varies three tone amplitudes and detuning increments $(a,b,a)$ in L/M/H order, keeping phases and duration fixed. It preserves the **change** in outer-tone separation, while the original L and H detunings differ. The evaluation-to-threshold field records the first exact simulated best-so-far **virtual-Z** score ≥0.999. Decimated traces can bracket the crossing. In SPSA, only the objective values fed to the updates carry synthetic perturbations; the winner and saved trajectory use exact simulation scores. The coefficient scan covers **0/8** exact independently specified ±5% junction-energy checkpoints. All 15 models held the shared $E_J$ at 10 GHz, while the separate checkpoint set includes common-scale and signed differential changes. These are authenticated saved endpoints and static diagnostics with no independent repropagation of the 60 optimizer records. [Saved endpoints](evidence/DEC08-A_tuneup_endpoints.json) · [Model correspondence inventory](evidence/DEC08-A_model_inventory.json)

## 4. Independent asymmetric gate validation

DEC08-B propagated the saved point 11 with all **80** final levels, lab-frame **CFM4**, **0.005 ns** timestep and **40,000** steps per pulse. The propagated point uses $\epsilon_J=0.0017$ and $\epsilon_{LK}=0.033$ at protected bias, the rounded scan settings derived from the underlying fit. Both pulses use the same 200 ns sin² envelope convention. The absolute carriers below include the saved detunings. The propagator therefore uses zero additional envelope detuning.

The target is defined inside the authenticated fitted eigensystem. For $u=G_{01}/|G_{01}|$, the raw-gauge target is $-i\left(\begin{smallmatrix}0&u\\u^*&0\end{smallmatrix}\right)$, with ordered logical states 0 and 1. Rephasing the second basis vector by $u^*$ makes $G_{01}$ positive and the target $-iX$. Both runs use this same convention. This validation is within-model. The December 5 best/80 logical target still lacks a phase-bearing bridge to the fitted basis. [Exact inputs](evidence/DEC08-B_pulse_inputs.json) · [Target receipt](evidence/DEC08-B_logical_target.json)

<!-- BEGIN B_WAVEFORMS -->

| Case | Tone | Peak (MHz) | Saved detuning (MHz) | Phase (rad) | Absolute carrier (GHz) |
| --- | --- | --- | --- | --- | --- |
| B | L | 9.630301722557885 | 22.55807749480406 | -1.0966645500088283 | 2.5640066334770935 |
| B | M | 27.06104112225005 | 0.6350162134435802 | -1.0930363058490178 | 2.9570708610602128 |
| B | H | 19.66418397328495 | 23.554651251020456 | -2.0467413098760145 | 5.52132318331073 |
| C | L | 8.706926163280167 | 23.0832952452093 | -1.0966645500088283 | 2.564531851227499 |
| C | M | 24.185186555672416 | 0.7683312122202841 | -1.0930363058490178 | 2.9572041760589896 |
| C | H | 22.817011233618928 | 24.079869001425696 | -2.0467413098760145 | 5.521848401061136 |

<!-- END B_WAVEFORMS -->

<!-- BEGIN B_ENDPOINTS -->

| Metric | B · Spectroscopy-calibrated | C · Frozen nm5 |
| --- | --- | --- |
| Strict fidelity | 0.9793001351862305 | 0.9998746442970406 |
| Virtual-Z fidelity | 0.9793053927956709 | 0.9998771095406968 |
| Worst-input final leakage | 0.001527251084554643 | 3.439872093617602e-05 |
| Mean final leakage | 0.0008799388737665186 | 2.592868375273666e-05 |
| Target-relative phase (rad) | 0.005704522560551441 | 0.0038462989278897964 |
| Isometry max entrywise defect | 4.476286008525676e-11 | 4.410560805467867e-11 |
| Transfer 0→1 | 0.9693725548888209 | 0.9998293157899351 |
| Transfer 1→0 | 0.9694235626637662 | 0.9998279414722611 |

<!-- END B_ENDPOINTS -->

Strict fidelity includes leakage through the unnormalized two-state transfer block $M$. Worst-input leakage is the largest eigenvalue of the leaked-column Gram matrix. Mean leakage averages the two logical input columns. The relative phase compares the off-diagonal transfers in the target frame, and isometry is the maximum entrywise defect of $Y^\dagger Y-I_2$ for the two final state columns $Y$. [Independent endpoint columns and completion receipts](evidence/independent_runs.json)

![Independent fitted-device infidelity and worst leakage](figures/01_fitted_gate.png)

*Figure 1. Saved independent k320/80 CFM4 metrics for the spectroscopy-calibrated and frozen nm5 pulses. The dashed line marks the strict 0.999 criterion. Both panels use logarithmic probability scales.*

## 5. Numerical integration and final-level truncation

DEC08-C kept the 80-level model, carrier frequencies, waveform and target fixed, and reduced the CFM4 step to **0.0025 ns** for **80,000** steps. The strict fidelity was **0.9998746415237346**, a signed change of **−2.7733060292689515 × 10⁻⁹**. All four preregistered checks passed. The fine isometry defect was $8.895\times10^{-11}$ against a $10^{-9}$ limit. Absolute changes in strict fidelity, virtual-Z fidelity and worst leakage were $2.7733\times10^{-9}$, $2.7740\times10^{-9}$ and $1.4400\times10^{-10}$, each against $10^{-6}$. The 0.005 ns result already clears the strict threshold by $8.7464\times10^{-4}$, far above the observed timestep change. Two steps support this decision for this frozen model and pulse. An observed convergence order or a rigorous integration-error bound would require additional evidence. [Timestep comparison](evidence/DEC08-C_comparison.json)

DEC08-D ran the leading 56 × 56 principal block with the same CFM4 timestep and the same pulse. The four matched endpoints distinguish the joint integrator-and-step change from the change in final-level count.

<!-- BEGIN D_ENDPOINTS -->

| Point | Numerical setting | Strict F | Virtual-Z F | Worst final leakage |
| --- | --- | --- | --- | --- |
| A | 56 midpoint / 0.01 ns | 0.9999540574585583 | 0.9999565205697859 | 2.8647979277600517e-05 |
| B | 56 CFM4 / 0.005 ns | 0.9999446013306028 | 0.9999470513464231 | 2.571713615188651e-05 |
| C | 80 CFM4 / 0.005 ns | 0.9998746442970406 | 0.9998771095406968 | 3.439872093617602e-05 |
| D | 80 CFM4 / 0.0025 ns | 0.9998746415237346 | 0.9998771067667307 | 3.4398576940339184e-05 |

<!-- END D_ENDPOINTS -->

<!-- BEGIN D_DELTAS -->

| Quantity | B − A | C − B | D − C | D − A | Closure residual |
| --- | --- | --- | --- | --- | --- |
| Strict F | -9.4561279554e-06 | -6.9957033562e-05 | -2.7733060293e-09 | -7.9415934824e-05 | 0.0 |
| Virtual-Z F | -9.4692233628e-06 | -6.9941805726e-05 | -2.7739660569e-09 | -7.9413803055e-05 | 0.0 |
| Worst leakage | -2.9308431257e-06 | +8.6815847843e-06 | -1.4399583683e-10 | +5.7505976627e-06 | 0.0 |

<!-- END D_DELTAS -->

The truncation increase in strict infidelity is dominated by **$6.55814\times10^{-5}$** of incomplete logical transfer; mean leakage contributes **$4.36044\times10^{-6}$**. The mean final population in states 56–79 is only **$1.136\times10^{-10}$**, although sampled transient population reaches approximately $3.1\times10^{-4}$ for each input. This is a collective effect of including the block. The data do not assign causality to individual states. The proposed 68-level replay was deferred and remains unexecuted. Full final-level, Stage-1 and spatial convergence remain open. [Truncation and population accounting](evidence/DEC08-D_comparison.json)

![Matched numerical comparison of strict infidelity and leakage](figures/02_numerical_comparison.png)

*Figure 2. The first point is Thomas’s saved midpoint result. The other three points are independently measured endpoints for the frozen nm5 pulse. The 56-to-80 comparison holds CFM4 and the timestep fixed.*

## 6. Parity-basis reconstruction and logical target authentication

DEC08-E authenticated all **15 bias packages**. It tested the 56-level parity reconstruction $H_\mathrm{rec}=S\operatorname{diag}(E-E_0)S^\dagger$ and $G_\mathrm{rec}=SGS^\dagger$ against synthetic common-reference rephasing and consistent biased-eigenstate rephasing. Both transformations preserve the corresponding observables when preparation, readout and target transform consistently. Independently rephasing the interpolation endpoints can change interpolated spectra and couplings. The sensitivity demonstrates why a common reference matters. Projected control phases agree empirically in the saved packages, so the test provides no evidence that Thomas applied inconsistent gauges.

The reconstruction is a finite-subspace congruence that omits components outside the saved biased span. At p09 the spectral Gram defect of the two projected protected logical rows is **$1.2523\times10^{-9}$**. This small defect supports an accurate logical embedding within the saved space. It does not authenticate the relative logical phase. The projected p00 and p09 control phases agree to $3.48\times10^{-14}$ rad, while the conditional missing-weight phase bound, about 0.01748 rad, remains above the $10^{-5}$ rad phase criterion. [Gauge and overlap diagnostics](evidence/DEC08-E_gauge_audit.json) · [Bias inventory](evidence/DEC08-E_overlap_inventory.json)

The saved naive strict counts are **18/29 parity-frame** and **10/29 eigen-frame**, including **7/15** and **5/15** coarse passes. The eight parity tune-ups give **4/8 nm5** and **7/8 grad9** strict passes. Naive strict 0.999 crossing brackets and straight-line estimates both depend on which logical target is used.

| Saved naive target | Theta bracket / estimate, in flux periods | Phi bracket / estimate, in flux periods |
|---|---|---|
| Protected parity frame | [1 × 10⁻⁵, 2 × 10⁻⁵] / 1.549 × 10⁻⁵ | [1 × 10⁻³, 3 × 10⁻³] / 1.315 × 10⁻³ |
| Reconstructed eigenframe | [0, 1 × 10⁻⁶] / 7.227 × 10⁻⁷ | [2 × 10⁻⁵, 5 × 10⁻⁵] / 2.032 × 10⁻⁵ |

The separate fine eigen-frame scan narrows the phi bracket to [2 × 10⁻⁵, 3 × 10⁻⁵] along its different reconstruction path. These are sampled brackets and interpolation estimates for positive offsets, with no validated continuous tolerance window. [Saved parity comparisons and full brackets](evidence/DEC08-E_study_audit.json)

**DEC08-F Outcome B.** Either the raw complex protected $G_{01}$ from each exact p00 and p09 overlap-row gauge, or the authenticated ordered complex bridge $\langle s^{(09)}_i|s^{(00)}_j\rangle$, is still required. For matched isolated states with $V_{09}=V_{00}D$, define $r=(g_{09}/g_{00})/|g_{09}/g_{00}|$. The p00-to-p09 coordinate map is $R_{90}=V_{09}^\dagger V_{00}=D^\dagger\sim\mathrm{diag}(1,r^*)$ up to common phase. The projected p00 anchor multiplier must also remain tied to the published target convention. [Phase bridge audit](evidence/DEC08-F_phase_bridge_audit.json)

For candidate input columns $A=S_{09}[0{:}2,:]^\dagger R_{90}D_{00,L}$, an admitted encoding would use $C=A(A^\dagger A)^{-1/2}$ and readout $C^\dagger$. With $Y=UC$ and $M=C^\dagger Y$, leakage comes from $(I-CC^\dagger)Y$ and worst leakage is $1-\sigma_{\min}(M)^2$ for isometric evolution. Synthetic checks distinguish this projector from leakage into biased energy indices 2 and above. No point-9 preparation or readout maps were frozen. Point-9 propagation remains on hold.

## 7. Effective logical idle Hamiltonian

DEC08-G extracted $F_0=0.00011644743646144207$ GHz, $\alpha_\phi=0.12508936200551915$ GHz per period and $\alpha_\theta=1.9911866610807825$ GHz per period. The latter numbers are also kHz per millionth of a period. The fit of each $\alpha$ uses the first positive point $f=10^{-4}$ and the magnitude of the logical matrix element. The single-axis model uses $H/h=-F_0Z/2+\alpha fX$, with X chosen separately per axis. Its splitting is $F(f)=\sqrt{F_0^2+4\alpha^2 f^2}$, and its mixing angle has $\tan\eta=2\alpha f/F_0$. A fixed offset coherently rotates the Bloch vector about the tilted axis. Noise samples vary both the tilt and the splitting.

Each saved held-out splitting was checked against both the projected two-state block and the leading fit within **1 kHz and 1%**, with the same diagonal-drift limits relative to $F_0$ and at least 0.99 logical-pair retention. Sampled positive points pass through **0.003 phi** and **0.001 theta**. At those endpoints the leading splitting errors are **+0.043485 kHz phi** and **−0.000405 kHz theta**, and the projected errors are **+0.024102 kHz** and **−0.043146 kHz**. At theta 0.01, the fitted coupling shifts the prediction about **+42.89 kHz** relative to the measured coupling insertion, nearly cancelling the projected-to-raw discrepancy of **−42.76 kHz**. Agreement of the leading splitting at that largest theta offset does not make the full adequacy test pass. [Full spectral audit](evidence/DEC08-G_spectral_audit.json)

Saved coherent idle and representative Gaussian averages were evaluated against ideal evolution at a stated reference. For example, a noiseless theta offset of $10^{-5}$ gives about **0.990072** average fidelity at 1 µs against protected idle. At 10 µs with a zero-mean 10-millionths RMS draw, the single-axis averages were approximately **0.9999232 phi** and **0.9261470 theta**. The latter combines transverse rotation errors and splitting fluctuations. Device-specific T₂* remains unmeasured in this work. [Coherent and ensemble examples](evidence/DEC08-G_idle_and_noise.json)

![Saved static splittings and leading model predictions](figures/03_flux_splitting.png)

*Figure 3. Saved positive-bias exact finite-model splittings and the leading single-axis model. Circles and crosses mark joint adequacy passes and failures. The dotted line marks the protected split. The model curve illustrates interpolation and extension between the sparse saved points.*

## 8. Conditional flux-noise budgets

Let $q=2\alpha f/F_0$, $x=\pi F_0t$ and $s=\sqrt{1+q^2}$. In the protected reference frame the half trace of $U_0^\dagger U_f$ is $a=\cos x\cos(xs)+s^{-1}\sin x\sin(xs)$. The exact per-draw average infidelity is $2(1-a^2)/3$. Expanding $a=1-q^2\sin^2x/2+O(q^4)$ and averaging gives
$$
1-\bar F=\frac83(\alpha\sigma_f/F_0)^2\sin^2(\pi F_0t)+O(\sigma_f^4).
$$
The short-time limit is $(2/3)(2\pi\alpha\sigma_ft)^2$. GHz times ns is dimensionless. The exact calculation used stable relative-unitary Pauli-vector components and 96- and 192-node Gaussian quadrature. Agreement across checked ensembles was within **$9.72\times10^{-17}$**. Ordered interval bounds and root brackets found the first crossing without assuming global monotonicity.

The calculation used $|f|\le 10^{-4}$ as the illustrative range, extending the positive-offset fit to negative flux by assuming a signed transverse term. The normalized Gaussian draws were confined to ±8 standard deviations. The excluded probability was $1.2442\times10^{-15}$, an absolute infidelity bound for that omitted probability alone. RMS caps were 12.5 millionths at zero mean and 11.25 millionths at theta mean $10^{-5}$. The offset-noise reference is noiseless idle at the same mean. It has a first-order splitting slope of **1.288653 kHz per millionth**.

<!-- BEGIN H_BUDGETS -->

| Idle | Target fidelity | Protected phi | Protected theta | Offset theta |
| --- | --- | --- | --- | --- |
| 20 ns | 0.999 | Unbracketed | Unbracketed | Unbracketed |
| 20 ns | 0.9999 | Unbracketed | Unbracketed | Unbracketed |
| 100 ns | 0.999 | Unbracketed | Unbracketed | Unbracketed |
| 100 ns | 0.9999 | Unbracketed | 9.79227 | 9.79227 |
| 200 ns | 0.999 | Unbracketed | Unbracketed | Unbracketed |
| 200 ns | 0.9999 | Unbracketed | 4.89941 | 4.89941 |
| 1 µs | 0.999 | Unbracketed | 3.16821 | 3.16806 |
| 1 µs | 0.9999 | Unbracketed | 1.00119 | 1.00114 |
| 5 µs | 0.999 | Unbracketed | 1.1723 | 1.10554 |
| 5 µs | 0.9999 | 5.89682 | 0.370447 | 0.349331 |
| 10 µs | 0.999 | Unbracketed | 2.06234 | 0.855017 |
| 10 µs | 0.9999 | 11.3765 | 0.714689 | 0.270431 |

<!-- END H_BUDGETS -->

RMS values in the table are **millionths of a flux period**. Unbracketed means the target was not reached within the supported RMS interval. Among the 36 cases there were 18 bracketed crossings and 18 unbracketed cases. The full numerical record gives each exact and weak estimate in fraction, millionths and induced RMS coupling in kHz, with cap values, brackets and convergence. The budgets are conditional effective-model requirements for the stated thresholds. A PSD amplitude at 1 Hz sets a spectral normalization. Converting it to RMS requires an integration band and a model for which fluctuations remain quasi-static. [Preregistration](evidence/DEC08-H_PREREGISTRATION.md) · [Full-precision budgets and revival probes](evidence/DEC08-H_idle_error_budget.json)

![Conditional first RMS threshold crossings](figures/04_flux_noise_budget.png)

*Figure 4. Exact first crossings at each diagnostic fidelity target. Open triangles mark RMS caps where no threshold crossing was bracketed. Horizontal marker offsets distinguish the cases at each evaluated duration.*

At the first nominal protected revival $T_0=1/F_0=\mathbf{8.587565604\ \mu s}$, the quadratic term vanishes. The exact per-draw error is $(2/3)\sin^2[\pi(s-1)]$, giving the leading Gaussian average $\pi^2 q_\mathrm{rms}^4/2$. At 1 millionth theta RMS this gives $6.7502\times10^{-6}$ versus an exact **$6.7303\times10^{-6}$**, mostly longitudinal in the protected frame. At 10 millionths, the quartic estimate is 0.06750 and the exact result is 0.04334. The recurrence suppresses leading transverse error but remains timing-sensitive and retains finite error from splitting variation. [Revival component diagnostics](evidence/DEC08-H_idle_error_budget.json)

![Exact idle infidelity around the nominal revival](figures/05_idle_revival.png)

*Figure 5. Exact average infidelity at the preregistered timing samples. Lines connect sampled values. The two panels use different vertical ranges to resolve the revival floors.*

## 9. Fast-flux Hamiltonian reconstruction and noise-framework audit

The netlist certifies the exact physical operator identity in a fixed basis
$$
H/h=H_0/h+\sum_{b=\phi,\theta}[(\cos\delta_b-1)B_{c,b}+\sin\delta_b B_{s,b}],\qquad
\delta_b=2\pi f_b .
$$
Each pair follows from the cosine and sine expansion of its Josephson term. At protection $B_c$ is even and $B_s$ odd under inversion. The reconstructed inputs use a finite biased span and separate regenerated protected row references, so their fitted operators inherit projection and phase limitations. The absolute-energy fit gives slope magnitudes **0.1250881860** and **1.9912564974** GHz per period for phi and theta, within **0.004%** of DEC08-G. The effective polynomial residual on the fitted surrogate is of order $10^{-14}$ GHz. It measures interpolation arithmetic, separate from physical model error. At the largest combined point the published first-12 comparison against the same reconstructed baseline differs by 15.72 kHz maximum, versus 224.04 kHz against the raw saved excitation energies. The combined points also include charge bias. [Static fit and parity diagnostics](evidence/DEC08-I_static_audit.json)

A uniform shift $c$ of the biased energies shifts the absolute reconstruction by $cSS^\dagger$. Ground subtraction and scalar restoration give a covariant diagnostic. The polar factor of the 80 × 80 overlap gives another alignment diagnostic, without recovering omitted physical information. At a 0.01-period theta offset, the absolute and ground-restored fitted 56-level traceless operators differ by **41.97 MHz** in spectral norm. The largest logical-to-nonlogical entry changes by **1.48 MHz**. These static differences motivate independent propagation after operator authentication. They do not establish an error in the saved pulse fidelity or leakage. [Energy-origin comparison](evidence/DEC08-I_static_audit.json)

![Static differences between reconstructed theta operators](figures/06_energy_origin.png)

*Figure 6. Differences relative to the absolute-energy fit, in the common numerical p00 convention used for the saved fits. Polar-80 is a diagnostic before the 56-level restriction. Neither bar set is a gate-error estimate.*

For $S_1(\nu)=A^2/\nu$, the inverse real FFT pairs the interior complex bins and gives variance $S_1(k\Delta\nu)\Delta\nu=A^2/k$. The even-length unpaired Nyquist bin receives **quarter weight** relative to this rectangular-bin convention. The low cutoff enters the added DC variance $A^2\max[0,\ln(\Delta\nu/\nu_{\rm low})]$ and does not mask positive bins. The 0.01 Hz default lies below the first bin in the saved scans. The mitigation grid has a 10 kHz first Fourier bin, so the 100 Hz, 1 kHz and 10 kHz tracking cuts remove the same DC component and give identical saved results. This ideal subtraction presumes knowledge of the offset. Recorded seeded checks confirm the generator’s expected power and independent per-loop draws within sampling uncertainty. They were completed during DEC08-I, with no new noise runs at closeout. [Noise normalization and saved DD audit](evidence/DEC08-I_noise_and_idle_audit.json)

Ideal XY-4 at 250 ns outperformed free idle at exact common checkpoints of 1 and 297 µs in the saved protected $A=1$ case. Several rounded columns compare different times. Near “21 µs,” free/Hahn use 21.45 µs, sync1 uses 17.18 µs, and XY-4 uses 21.00 µs. The noise-free reference includes the same pulses, timing and static offset per endpoint. DD assumes perfect instantaneous pulses. At 21 µs the XY-4 result includes 42 ideal Y rotations, and its mean 0.9990358 exceeds 0.999 by less than one marginal Monte Carlo standard error. The logical-splitting mitigation study holds slopes and noise fixed while scaling only $F_0$. A device redesign can change those slopes, protection, leakage and other decay channels. The golden-rule normalization yields a model parity-flip rate. It does not establish an experimental coherence time. [Sequence timing and Monte Carlo evidence](evidence/DEC08-I_noise_and_idle_audit.json)

The frozen theta pulse uses amplitude **0.01 periods**, edge parameter **0.5 ns**, width **12.557132530082319 ns**, and duration **15.557132530082319 ns**. Thomas’s saved fidelity is **0.9999720767240471 strict** and **0.9999936700056549 virtual-Z**, with worst-input leakage **$1.4456228083367528\times10^{-8}$**. The score uses the $H_0$ interaction picture. These are authenticated saved 56-level results, with no independent fast-flux run. **DEC08-J Outcome B.** Protected k320/80 energies, parity and complex G exist, but the checked packages lack directly projected theta $B_c,B_s$ tied to that same eigensystem. The direct static comparison did not proceed. [Frozen candidate and scoring](evidence/DEC08-I_CANDIDATE_PREREGISTRATION.md) · [Saved pulse endpoints](evidence/DEC08-I_pulse_endpoints_audit.json) · [Operator availability](evidence/DEC08-J_availability.json)

## 10. Outstanding external dependencies

| Missing evidence | Scientific decision it enables |
|---|---|
| Raw protected p00 and p09 $G_{01}$ in their exact overlap-row gauges, or the equivalent authenticated two-state overlap | Authenticate the point-9 logical target and admit a separate parity-frame validation |
| Direct theta $B_c,B_s$, $H_0$ or energies, and complex G from one ordered protected k320/80 reference | Compare the fixed-basis operators at the frozen theta pulse amplitude before admitting 80-level propagation |
| Mean theta flux, control conversion and calibrated noise statistics and bandwidth | Test the quasi-static assumption and turn the conditional budget into a device-specific model prediction |
| December 5 best/80 phase-bearing reference and cutoff transport | Authenticate the earlier cross-cutoff logical target independently of the fitted-device target convention |

The 68-level replay, unsupported ±5% junction grid and frozen fast-flux candidate remain unexecuted. Existing phase, point-9 and cutoff holds remain active. No outreach was sent during closeout.

## 11. Scientific conclusions

The fitted-device nm5 gate clears strict 0.999 on the authenticated k320/80 model, with the observed timestep change far smaller than the final-level change. The parity-frame savings and strong logical overlap support a protected-target comparison once its phase is authenticated. Subspace retention, target-phase agreement and physical-cutoff convergence remain separate tests. The small-offset idle model quantifies conditional one-axis requirements, with a time-dependent transverse contribution and splitting-induced error at revivals and biased means. The fast-flux results now have a concrete static operator check to clear before further propagation.

| Independent DEC08 execution | Count or scope |
|---|---|
| New driven gate propagations | **4**, with two in B, one in C and one in D |
| New physical circuit eigensolves and new physical asymmetric configurations | **0** each |
| New pulse optimizations and HPC submissions | **0** each |
| Small-matrix diagnostics | Saved overlap, endpoint and Hamiltonian operations plus synthetic gauge and quaternion checks |
| Analytical work and bounded noise analysis | Exact two-level quasi-static quadrature in G/H and synthetic Fourier diagnostics in I |
| Closeout scientific execution | No new propagation, eigensolve, optimization, noise simulation or HPC submission |

The four executed propagations are tied to dispatch, successful watchdog and batch receipts, endpoint hashes and independent endpoint metric checks. Thomas’s prior studies are recorded separately. [Execution receipt and endpoint columns](evidence/independent_runs.json)

## 12. Reproduction and evidence inventory

All numerical tables and figures can be regenerated or checked from the compact publication evidence. The four saved endpoint column pairs suffice to recompute target-relative fidelity, leakage and the matched differences. The original tracked scientific inputs are identified by repository-relative names, full research pins and Git and SHA-256 hashes. Regenerating the figures does not launch a circuit or noise simulation. [Reproduction instructions and evidence index](REPRODUCE.md) · [SHA-256 manifest](SHA256SUMS)
