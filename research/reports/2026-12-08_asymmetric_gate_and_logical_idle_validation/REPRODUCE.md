# Evidence inventory and reproduction

This publication separates independently computed endpoints from authenticated saved upstream results. Each evidence JSON preserves full precision. Package provenance records the DEC08-A through J task pins, historical sandbox paths and source hashes. Historical sandbox paths are relative to their original research worktree and are provenance locators. The tracked input paths in the same inventory resolve in the Git history at their named commits. [Provenance](evidence/provenance.json)

## Evidence index

| Task | Evidence in this publication |
|---|---|
| A | [15-model inventory](evidence/DEC08-A_model_inventory.json) and [75 baseline/strategy endpoints](evidence/DEC08-A_tuneup_endpoints.json) |
| B | [Exact waveforms and physical settings](evidence/DEC08-B_pulse_inputs.json), [complex target convention](evidence/DEC08-B_logical_target.json), and [B–D independent endpoint columns and dispatch provenance](evidence/independent_runs.json) |
| C–D | [Timestep checks](evidence/DEC08-C_comparison.json) and [truncation, transition and leakage accounting](evidence/DEC08-D_comparison.json) |
| E | [Gauge diagnostics](evidence/DEC08-E_gauge_audit.json), [overlap inventory](evidence/DEC08-E_overlap_inventory.json) and [strict pass counts and brackets](evidence/DEC08-E_study_audit.json) |
| F | [Phase bridge outcome and synthetic encoded-leakage diagnostics](evidence/DEC08-F_phase_bridge_audit.json) |
| G | [Spectral and held-out model checks](evidence/DEC08-G_spectral_audit.json) and [idle and illustrative Gaussian results](evidence/DEC08-G_idle_and_noise.json) |
| H | [Preregistration](evidence/DEC08-H_PREREGISTRATION.md), [model receipt](evidence/DEC08-H_model_receipt.json) and [36 threshold searches and revival diagnostics](evidence/DEC08-H_idle_error_budget.json) |
| I | [Static flux and energy-origin analysis](evidence/DEC08-I_static_audit.json), [Fourier and DD diagnostics](evidence/DEC08-I_noise_and_idle_audit.json), [20 saved pulse outcomes](evidence/DEC08-I_pulse_endpoints_audit.json) and [frozen candidate](evidence/DEC08-I_CANDIDATE_PREREGISTRATION.md) |
| J | [Bounded availability inventory for direct operators](evidence/DEC08-J_availability.json) |

Selected original historical records are byte-identical. The independent-run bundle extracts only the two final complex columns per run, selected numerical outputs and completion provenance. Sampled trajectories, raw model eigensystem dumps, local worktree records, and temporary execution logs are outside this publication. All publication payload files have SHA-256 entries in [SHA256SUMS](SHA256SUMS).

## Reproduce the tables, figures and static checks

From this report directory, use Python 3.10 or newer, NumPy, and Matplotlib.

```sh
shasum -a 256 -c SHA256SUMS
python -B verify_results.py
python -B verify_static.py
python -B make_figures.py
```

`verify_results.py` recomputes strict and virtual-Z fidelity, transfer probabilities, phases and leakage from the saved columns, checks telescoping differences and validates the generated Markdown tables. Its `--write-tables` option regenerates those tables. It also checks the saved quadrature tolerances, leading weak-noise budgets and the analytical FFT variance. `verify_static.py` reads a handful of already tracked NPZs from their pinned Git history and verifies the protected splitting, flux slopes, covariance under saved-block rephasing, and the candidate-amplitude static energy-origin differences. `make_figures.py` renders six figures from the summarized evidence. PNG bytes can vary between library and font versions. The checksum check verifies the committed artifacts before rerendering.

These scripts do not propagate gates, generate noise realizations or solve a physical circuit. They check the stored scientific outputs and regenerate their presentation. The original independent integrator was the pinned full lab-frame CFM4 kernel with the settings in the evidence bundle. The held protocols remain outside the reproduction commands.
