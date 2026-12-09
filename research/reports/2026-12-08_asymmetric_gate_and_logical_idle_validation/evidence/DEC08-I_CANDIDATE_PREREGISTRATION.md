# DEC08-I · Frozen candidate for independent fast-flux validation

**December 9, 2026 · DEC08 research block · HOLD, unexecuted**

One candidate is frozen from row 17 (zero-based) of the committed 20-row theta scan at 34dd44935b3b60cfd6e6725f49f3e3eb4a20eb2a. Use the protected operating point as idle, with ng = 0, phi_ext = 0 and theta_ext = π, and the same nominal k320 physical configuration. Only theta is pulsed. The amplitude is 0.01 flux periods, the Gaussian edge parameter is 0.5 ns, the width is 12.557132530082319 ns, and the total duration is 15.557132530082319 ns. The rise and fall centres are 1.5 and 14.057132530082319 ns. Evaluate the saved waveform on [0,T], with no baseline adjustment, width calibration or optimization.

$$
f(t)=\frac{0.01}{2}\left[\operatorname{erf}\frac{t-1.5}{\sqrt2(0.5)}
       -\operatorname{erf}\frac{t-14.057132530082319}{\sqrt2(0.5)}\right],
       \qquad d_\theta(t)=2\pi f(t).
$$

The saved midpoint grid used ceiling(T / 0.02 ns) = 778 steps. The target is $-iX$ in the ordered protected parity basis with $G_{01}$ real positive, scored on $U_I(T)=e^{+i2\pi H_0T/h}U_{\rm lab}(T)$. Use the same H₀ in the driven and reference evolution. Report strict fidelity first, independently report the virtual-Z optimum, and report worst-input leakage into the complement of the same protected logical subspace. Save the complex logical transfer block and the 2 × 2 leakage Gram matrix. Nominal saved reference values are F = 0.9999720767240471, F_vz = 0.9999936700056549, leakage = 1.4456228083367528e-8. The published +1% amplitude endpoint is provenance, outside this single candidate.

If later authorized and admitted, use the authenticated 80-level fixed-basis parent and keep the same waveform, model parameters and target. Check timestep convergence at ceiling(T/0.01 ns) and ceiling(T/0.005 ns) midpoint steps. Require absolute changes ≤1e-6 in both fidelities and ≤1e-8 in leakage, otherwise report timestep convergence unresolved. Compare the converged result with the saved 56-level endpoint and report any discrepancy as a cross-model discrepancy unless attribution is isolated. A single result supports only the named finite parent and pulse.

**Admission remains on hold.** Require a source-bound common ordered protected basis for H₀, the flux operators and logical X, with a phase-bearing binding meeting the relevant DEC08-E/F provenance and phase requirements. Require origin-covariant fixed-basis 80-level flux operators or evidence bounding both the origin and truncated-complement contributions at the pulse amplitude, including the couplings from the logical block to retained nonlogical states. Bind the physical parameter set, operator units, cutoff and scalar convention to the same export. Neither the fit against the current saved overlaps nor polar unitarization supplies that provenance or an omitted-space bound. The DEC08-F and point-9 holds stay in effect. This preregistration authorizes no execution.
