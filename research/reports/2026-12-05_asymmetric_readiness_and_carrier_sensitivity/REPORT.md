# Three-tone Gridium control: asymmetry readiness and carrier sensitivity

**December 5, 2026 work block — CLOSED by MAIN CHAT on December 6, 2026.** Prepared for Thomas from authenticated saved evidence. Scope is DEC05-A through DEC05-K. **DEC05-L was proposed and not executed.** No simulations ran during closeout. This report does not change the status of the separate November work.

## Objective and scope

Thomas's target is a symmetric sin² baseline with strict lab-frame fidelity at least 0.999 at the protected flux point. The fabrication study will vary each kite junction's Josephson energy independently by up to ±5%, with symmetric capacitors. It asks whether a symmetric pulse is a practical starting point for experimental optimization. Start with carrier frequencies and amplitudes, and introduce phase or duration freedom only if that restricted search is insufficient.

| Task | Authenticated outcome | New saved-model propagations |
|---|---|---:|
| DEC05-A | Read-only repository integration and scientific-readiness audit | 0 |
| DEC05-B | Complex tracking, parity rotation and gauge repairs. 25 synthetic tests passed | 0 |
| DEC05-C | Physical reference stopped before execution at static resource preflight | 0 |
| DEC05-D | No suitable eigenvector export in accessible archives. Lawrencium scratch unavailable | 0 |
| DEC05-E | Asymmetric transfer framework. 28 synthetic tests passed | 0 |
| DEC05-F | Nominal reproduction and H-only ±0.1 MHz | 3 |
| DEC05-G | H-only +0.05 MHz. Execution passed and the quadratic accuracy criterion failed | 1 |
| DEC05-H | L-only and M-only ±0.1 MHz | 4 |
| DEC05-I/J/K | M/H, L/H and L/M joint shifts, one each | 3 |
| **Total** | **0 physical circuit eigensolves, 0 asymmetric physical models, 0 pulse optimizations, 0 HPC submissions by these tasks** | **11** |

Dispatch, watchdog completion, final-column archive and result records agree on the count. Thomas's historical solve and validation are source evidence outside this count. [Execution ledger and numerical results](evidence/carrier_results.json)

## Authenticated symmetric reference

Thomas's pinned source is **12f86fe9b0a9428b647ed7570a0e9e9cd6f3db9c**. The ACTIVE symmetric four-mode model uses the following energies in $h$ GHz and flux phases in radians.

| Configuration | Exact values |
|---|---|
| Circuit energies | EJ=10, EC=0.5, EL=ELK=0.2, EJS=4, ECS=8, eC=2.5, eP=5.5 |
| Asymmetries and offset charge | eps_J=eps_LK=ng=0 |
| Protected flux point | phi_ext=0, theta_ext=π |
| Primitive charge and phase grids | n1max=6, N2=N3=101, L2=26, L3=30 |
| Coupled basis and control truncation | N4=12, nkeep=320, nlev=80, with Stage-1 parity sectors |

Every propagation used the saved 80 energies and full complex grid_phi matrix, $T=200$ ns, and fourth-order commutator-free Magnus propagation (CFM4) with $\Delta t=0.005$ ns. The drive sums cosine carriers in GHz with saved phases in radians, each multiplied by its **peak** amplitude and $\sin^2(\pi t/T)$. Amplitudes in MHz are multiplied by $10^{-3}$ in the GHz Hamiltonian. With the November convention $2\sin^2(\pi t/T)$, equivalent amplitude coefficients would be half those listed. The abstract drive has no established calibration to a physical microwave line.

| Tone | Bare reference (GHz) | Optimized detuning (MHz) | Absolute carrier (GHz) | Peak amplitude (MHz) | Phase (rad) |
|---|---:|---:|---:|---:|---:|
| L | 2.54895993136594 | 22.55807749480406 | 2.571518008860744 | 9.630301722557885 | −1.0966645500088283 |
| M | 2.94399086552078 | 0.6350162134435802 | 2.9446258817342232 | 27.06104112225005 | −1.0930363058490178 |
| H | 5.492844379058687 | 23.554651251020456 | 5.5163990303097075 | 19.66418397328495 | −2.0467413098760145 |

Strict lab-frame fidelity is $F=[\mathrm{Tr}(M^\dagger M)+|\mathrm{Tr}(X^\dagger M)|^2]/6$, where $M$ is the unnormalized logical block and $X=-i\sigma_x$ in the nominal $G_{01}>0$ gauge. There is no loss normalization or fitted phase. Virtual-Z fidelity is separate. For the final nonlogical output columns $K$, worst-case leakage is $\lambda_{\max}(K^\dagger K)$ and mean leakage is $\mathrm{Tr}(K^\dagger K)/2$.

The saved nominal result is **0.9995489008558841** strict fidelity and **0.00024244278193005336** worst-case final leakage. Independent nominal values are **0.9995489008474676** and **0.00024244278192563415**, with absolute errors of **$8.42\times10^{-12}$** and **$4.42\times10^{-15}$**. Nominal logical-column isometry error was $2.11\times10^{-11}$. This reproduces saved reduced-model dynamics. Independent physical eigensystem validation and cutoff convergence remain open. [Reference, exact inputs and hashes](evidence/reference.json)

## Independent kite-junction variations

The netlist uses $E_{J1}=E_J(1-\epsilon_J)$ and $E_{J2}=E_J(1+\epsilon_J)$. To obtain $E_{Ji}=E_{J,\mathrm{nom}}(1+\delta_i)$ independently, use

$$
E_J=E_{J,\mathrm{nom}}\left(1+\frac{\delta_1+\delta_2}{2}\right),
\qquad
\epsilon_J=\frac{\delta_2-\delta_1}{2+\delta_1+\delta_2}.
$$

The common change is $(\delta_1+\delta_2)/2$ and the differential change before rescaling is $(\delta_2-\delta_1)/2$. Varying only $\epsilon_J$ holds the junction-energy sum fixed and excludes common changes. The mapping leaves both kite capacitances equal and preserves EC, ECS, eC, eP, EL, ELK, eps_LK, EJS, ng, phi_ext and theta_ext. Each Josephson term is inversion even at this bias regardless of prefactor. The parity-sector decomposition remains applicable in principle. Mirror-ring equality, state order and quantitative protection still require evaluation.

## Physical tracking and logical gauge

The physical overlap uses $c=\langle\mathrm{prev}_{\rm raw}\mid\mathrm{new}_{\rm raw}\rangle$. Multiplying the new vector by the previous multiplier times $c^*/|c|$ makes its overlap with the aligned previous vector real-positive. The upstream factor $c/|c|$ doubled complex phases. The repaired tracker handles permutations and multiple segments, restricts matching by parity and rejects vanishing, competing or incompatible matches with explicit diagnostics.

The previous parity rotation mixed distinct energies in a near-degenerate group while the downstream energy representation retained only the diagonal. A synthetic pair split by $4\times10^{-4}$ GHz produced a residual of $2.83\times10^{-4}$ GHz and off-diagonal error of $2.00\times10^{-4}$ GHz. The repair confines parity rotations to roundoff-scale degeneracies. Exact and split toy eigenbasis residuals and diagonal errors were below $1.8\times10^{-15}$ GHz afterward. Rotating a resolved subspace for analysis requires its full transformed Hamiltonian.

Under a basis change $S$, transform $H,G,U$ as $S^\dagger(\cdot)S$ and the logical target as $S_L^\dagger X S_L$. The nominal $G_{01}>0$ gauge fixes the initial target. Carry it and the logical labels forward along the overlap path. Weak or zero $G_{01}$ requires an explicit target when automatic gauge fixing is requested. The maximum absolute synthetic deviations in DEC05-B for strict fidelity, virtual-Z fidelity and populations were $4.44\times10^{-16}$, and for worst leakage $2.78\times10^{-17}$. DEC05-E strict/virtual-Z/leakage differences under a permutation and complex rephasing were $5.55\times10^{-16}$, $3.33\times10^{-16}$ and $5.55\times10^{-17}$.

DEC05-B's upstream baseline had 13 passes and 12 failures, followed by 25 passes after repair. DEC05-E passed 28 tests, including 11 new cases. Both patches are provided for review, with no changes to shared production code. Physical label, eigenpair, parity and gauge validation remains pending. [Test receipts](evidence/synthetic_test_receipts.json) · [DEC05-B patch](evidence/dec05b_tracking_gauge.patch) · [DEC05-E patch](evidence/dec05e_asymmetric_sensitivity.patch)

## Asymmetric pulse-transfer framework

| Case | Controls and purpose |
|---|---|
| A. Identical lab waveform | Freeze absolute carriers, peak amplitudes, phases and duration. Measures transfer before spectroscopy. |
| B. Spectroscopy-calibrated carriers | Shift by the tracked primary-ring bare frequencies. Preserve optimized detunings and all other pulse settings. |
| C. Restricted optimization | Start at B. Vary only three absolute frequencies and three peak amplitudes. |
| D. Extended optimization | After a completed below-target C search, allow explicitly selected phase or duration changes. |

The framework rejects absent or ambiguous physical correspondence and distinguishes waveform differences against A and B. The eight preregistered points are $(+5\%,0),(-5\%,0),(0,+5\%),(0,-5\%),(+5\%,+5\%),(-5\%,-5\%),(+5\%,-5\%),(-5\%,+5\%)$. These are deterministic single-junction, common and differential contrasts, without probability weights. A future sampled ensemble needs an explicit fabrication distribution and independence model. **No checkpoint ran.** [Preregistrations](evidence/preregistrations.json)

## Physical reference blocker

Lawrencium job **28389342_10** held vectors in memory, but its standard ladder output supplies only E, w1, parity and G. Tracking requires full-precision Stage-1 **V of shape 132613 × 320** and final coupled **W of shape 3840 × 80**, or equivalent factors with a reversible physical mapping. The primitive basis is in C order $(\theta_3,\theta_2,n_1)$ with $n_1=-6,\ldots,6$. The export must include actual primitive grids, fourth-mode Fock basis dimension and oscillator width, coupled basis order, full-precision energies, parity sectors, complex grid_phi, gauge and logical/ring labels, residuals and provenance.

DEC05-C stopped before a static solve. Historical peak process RSS was **7.47 GiB** against the **2.5 GiB** ceiling. At the parity merge, simultaneously live vector payloads alone were estimated at 2.85 GiB during concatenation and 3.48 GiB during final selection. The historical solve took **1794.9 s**, beyond the **900 s** static watchdog. DEC05-D found no suitable existing export in accessible archives. Lawrencium scratch access was unavailable. **The physical reference remains pending.** The historical spectra and operator fingerprints cannot establish physical-overlap correspondence to Thomas's eigenvectors. [Readiness and stop records](evidence/readiness.json)

## Independent carrier sensitivity

All offsets change only the named carrier. Fidelities, leakages and transfer probabilities below are dimensionless. Relative phase is $\arg(M_{01}/M_{10})$.

| Point | Strict F | Virtual-Z F | ΔF | Worst leakage | Mean leakage | Transfer 0→1 / 1→0 | Phase (rad) | ≥0.999 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | 0.9995489008474676 | 0.9995549486080136 | +0.0000000000 | 0.0002424428 | 0.0001606397 | 0.9994095726 / 0.9994159128 | 0.00602561 | Pass |
| L −0.1 MHz | 0.9977340538848588 | 0.9977434057256946 | -0.0018148470 | 0.0002641784 | 0.0002095569 | 0.9967172172 / 0.9967225569 | 0.00750306 | Fail |
| L +0.1 MHz | 0.9997657244411476 | 0.9997693216384526 | +0.0002168236 | 0.0002289082 | 0.0001467647 | 0.9997238247 / 0.9997309050 | 0.00464641 | Pass |
| M −0.1 MHz | 0.9975310823963985 | 0.9975404422336626 | -0.0020178185 | 0.0002622374 | 0.0001999246 | 0.9964075359 / 0.9964137154 | 0.00750744 | Fail |
| M +0.1 MHz | 0.9997227228614519 | 0.9997263142005023 | +0.0001738220 | 0.0002274733 | 0.0001481573 | 0.9996601222 / 0.9996669777 | 0.00464277 | Pass |
| H −0.1 MHz | 0.9996507881358498 | 0.9996543960536975 | +0.0001018873 | 0.0002310070 | 0.0001475728 | 0.9995510591 / 0.9995597019 | 0.00465373 | Pass |
| H +0.1 MHz | 0.9972377167468292 | 0.9972470311943451 | -0.0023111841 | 0.0002602367 | 0.0001953111 | 0.9959662852 / 0.9959701195 | 0.00749087 | Fail |
| H +0.05 MHz | 0.9987343488685817 | 0.9987419188359999 | -0.0008145520 | 0.0002506105 | 0.0001748822 | 0.9981978006 / 0.9982028381 | 0.00674551 | Fail |

| Carrier | Centered fidelity slope, MHz⁻¹ | Centered fidelity curvature, MHz⁻² |
| --- | ---: | ---: |
| L | +0.01015835 | -0.15980234 |
| M | +0.01095820 | -0.18439964 |
| H | -0.01206536 | -0.22092968 |

H produced the largest measured loss. At −0.1 MHz, L and M fell below 0.999 while H improved. At +0.1 MHz, H fell below 0.999 while L and M improved. Incomplete logical transfer accounts for roughly 97–98% of the added infidelity on the three harmful sides. At L+ and M+, mean leakage accounts for the largest remaining endpoint error after transfer improves. The accounting is
$1-F=\bar L+[2(|M_{00}|^2+|M_{11}|^2)+(|M_{01}|-|M_{10}|)^2]/6+(F_{\rm vZ}-F)$.
These are mean leakage, incomplete transfer and relative-phase contributions, respectively. The decomposition does not isolate a causal transition.

Best/80 states 68 and 69 recur among the dominant endpoint leakage destinations and account for about 51–67% of basis-input final leakage across the six ±0.1 MHz points. States 2, 3, 10 and 11 dominate transient occupation sampled at 0.5 ns. These labels do not establish correspondence to November states by index. The numerical evidence retains all per-case endpoint and sampled transient rankings.

**DEC05-G failed its quantitative prediction criterion.** The quadratic predicted 0.9986694709 at H +50 kHz and the measurement was 0.9987343489. The absolute error, $6.49\times10^{-5}$, exceeds the preregistered $5\times10^{-5}$. Both fall below 0.999. The measured sign-change bracket is **0–50 kHz** assuming continuity. The interpolated +34.56 kHz crossing is a model guide, with no established calibration tolerance or unique crossing.

![Measured independent carrier fidelity and preregistered H interpolation](figures/01_independent_carriers.png)

## Correlated carrier compensation

For pair $a,b$, the additive predictor is $F_a+F_b-F_0$, and the residual is $I_{ab}=F_{ab}-F_a-F_b+F_0$. The forward mixed contrast divides the residual by $0.01\,\mathrm{MHz}^2$. Analogous comparisons for leakage, both transfers and all infidelity components are in the numerical evidence.

| Point | Strict F | Virtual-Z F | ΔF | Worst leakage | Mean leakage | Transfer 0→1 / 1→0 | Phase (rad) | ≥0.999 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M/H +0.1 MHz | 0.9994374919110278 | 0.9994435110348118 | -0.0001114089 | 0.0002428970 | 0.0001610187 | 0.9992436216 / 0.9992479302 | 0.00601183 | Pass |
| L/H +0.1 MHz | 0.9993434625991463 | 0.9993494889317064 | -0.0002054382 | 0.0002462364 | 0.0001587217 | 0.9991012108 / 0.9991059777 | 0.00601586 | Pass |
| L/M +0.1 MHz | 0.9990900789321753 | 0.9990919424856285 | -0.0004588219 | 0.0002174522 | 0.0001509494 | 0.9987099705 / 0.9987168063 | 0.00334600 | Pass |

| Pair | Additive F | F interaction residual | Forward mixed difference, MHz⁻² |
| --- | ---: | ---: | ---: |
| M/H +0.1 MHz | 0.9974115387608133 | +0.0020259532 | +0.20259532 |
| L/H +0.1 MHz | 0.9974545403405091 | +0.0018889223 | +0.18889223 |
| L/M +0.1 MHz | 0.999939546455132 | -0.0008494675 | -0.08494675 |

M/H and L/H joint positive shifts preserve the nominal drive closure of −0.255140 MHz and recover the strict target. About 98.9% and 98.8%, respectively, of the improvement over their additive predictions comes from restored logical transfer. L/M changes closure by +0.2 MHz and produces a negative interaction but still meets the target. Relative to nominal, L/M loses fidelity through worse transfer despite slightly improved leakage and relative phase.

The saved primary ring 0→2→10→1 and mirror 1→3→11→0 have bare closure +0.106418 and −0.106418 MHz. Under the closure-preserving shifts, individual detunings still change by +0.1 MHz for the moved tones. These results support the compensation hypothesis for this model. The detuning changes prevent isolating closure as a unique mechanism.

![Measured correlated fidelity versus the additive null](figures/02_correlated_compensation.png)

## Finite-difference frequency curvature

The coordinate fidelity finite-difference gradient from ±0.1 MHz is $(0.01015835,0.01095820,-0.01206536)\,\mathrm{MHz}^{-1}$. The closure-normal projection is $+0.01915759\,\mathrm{MHz}^{-1}$, accounting for **99.50% of squared estimated gradient magnitude**.

In L/M/H order, the finite-difference curvature surrogate in MHz⁻² is

$$
C=\begin{pmatrix}
-0.15980234 & -0.08494675 & +0.18889223\\
-0.08494675 & -0.18439964 & +0.20259532\\
+0.18889223 & +0.20259532 & -0.22092968
\end{pmatrix}.
$$

The eigenvalues are **−0.51696683, −0.08660234 and +0.03843751 per MHz²**. The dominant negative eigenvector projects **0.989943** onto the signed closure normal. The Frobenius projection onto $v_1v_1^\mathsf{T}$ has coefficient −0.50600008 per MHz², captures **92.69% of squared Frobenius norm**, and leaves a **27.04% relative Frobenius residual**. The normal-to-plane couplings are +0.015636 and +0.075248 per MHz². The in-plane block has eigenvalues −0.087160 and +0.028028 per MHz².

An equivalent frequency parameterization, with all three degrees of freedom retained, is

$$
q_1=(\delta f_L+\delta f_M-\delta f_H)/\sqrt{3},\quad
q_2=(\delta f_L-\delta f_M)/\sqrt{2},\quad
q_3=(\delta f_L+\delta f_M+2\delta f_H)/\sqrt{6}.
$$

The diagonal entries use centered ±0.1 MHz stencils and the mixed entries use forward 0.1 MHz squares. Their truncation errors differ. The spectrum and rank comparison do not establish an exact Hessian, exact rank or a guaranteed insensitive direction.

![Finite-interval curvature matrix and spectrum](figures/03_frequency_curvature.png)

## Limitations and priorities

The tracking-capable physical reference is pending. No asymmetric physical sensitivity or optimization result exists. Authenticate a V/W export and verify state identity, residuals and logical gauge before separately authorizing the deterministic checkpoints and A/B/C comparisons. Closure coordinates are a candidate parameterization, with no demonstrated asymmetric optimization improvement.

No full six-dimensional control Hessian has been measured. Independent amplitude sensitivity was proposed but not executed, and frequency-amplitude interactions remain unmeasured. Full cutoff convergence and physical microwave-drive calibration are unresolved. Symmetric carrier sensitivity cannot substitute for fabrication-asymmetry sensitivity. **DEC05-L**, the proposed L +0.1 MHz and M −0.1 MHz in-plane point with H fixed, **was not executed**.

## Evidence and closure

See [MANIFEST.md](MANIFEST.md) for the inventory, hashes and postprocessing instructions. Each prior sandbox manifest was verified, and each saved propagation's endpoint archive was reopened to verify the primary metrics. This package contains selected numerical records and test receipts. The original and isolated working trees, backups, historical evidence, LU cleanup, watchdog repair and pending eigenvector job were preserved. Original work-block markers in archived evidence reflect their recording dates. This report and the appended update record the subsequent closure.
