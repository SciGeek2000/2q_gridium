"""Recompute saved endpoint metrics and publication tables without propagation."""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

BASE = Path(__file__).resolve().parent


def read(name):
    return json.loads((BASE / "evidence" / name).read_text())


def decode(parts):
    arr = np.asarray(parts)
    return arr[..., 0] + 1j * arr[..., 1]


def checked_runs():
    runs = read("independent_runs.json")
    assert runs["counts"] == {"DEC08-B": 2, "DEC08-C": 1, "DEC08-D": 1, "total": 4}
    target = read("DEC08-B_logical_target.json")
    x = decode(target["target_positive_gauge_real_imag"])
    levels_and_steps = [(80, 40000), (80, 40000), (80, 80000), (56, 40000)]
    for (key, run), (levels, steps) in zip(runs["runs"].items(), levels_and_steps, strict=True):
        saved = run["saved_result"]
        u = decode(run["saved_output_columns_real_imag"])
        assert run["completed"] and run["independent_endpoint_verification"] == "PASS"
        assert u.shape == (levels, 2) and saved["configuration"]["steps"] == steps
        assert saved["configuration"]["T_ns"] == 200 and saved["configuration"]["dt_ns"] * steps == 200
        assert key[-1] == run["dispatch_case"]
        m, k = u[:2], u[2:]
        gram = k.conj().T @ k
        fit = (np.vdot(m, m).real + abs(np.trace(x.conj().T @ m))**2) / 6
        vz = (np.vdot(m, m).real + (abs(m[0, 1]) + abs(m[1, 0]))**2) / 6
        checks = {
            "F": fit, "F_vz": vz, "mean_final_leakage": np.trace(gram).real / 2,
            "worst_final_leakage": np.linalg.eigvalsh(gram)[-1],
            "transfers_0_to_1_1_to_0": np.abs([m[1, 0], m[0, 1]])**2,
            "relative_logical_phase_rad": np.angle((m[0, 1] / x[0, 1]) * (m[1, 0] / x[1, 0]).conjugate()),
            "isometry_max_element": np.abs(u.conj().T @ u - np.eye(2)).max(),
        }
        for quantity, expected in checks.items():
            np.testing.assert_allclose(saved[quantity], expected, atol=1e-12, rtol=0, err_msg=f"{key}/{quantity}")
    return {key: r["saved_result"] for key, r in runs["runs"].items()}


def check_saved_summaries(runs):
    a = read("DEC08-A_tuneup_endpoints.json")
    expected = {"naive": 9, "nm5": 15, "nm9": 15, "spsa9": 12, "grad9": 15}
    assert len(a) == 75 and len(read("DEC08-A_model_inventory.json")) == 15
    for name, count in expected.items():
        cases = [r for r in a if r["strategy"] == name]
        assert len(cases) == 15
        assert sum(r["F"] >= .999 for r in cases) == sum(r["F_vz"] >= .999 for r in cases) == count
    c = read("DEC08-C_comparison.json")
    assert len(c["operational_criteria"]) == 4
    assert all(r["passed"] and r["value"] <= r["limit"] for r in c["operational_criteria"].values())
    d = read("DEC08-D_comparison.json")
    for metric, entries in d["telescoping"].items():
        cases = d["reference_and_measured_points"]
        for name, key in (("B", "DEC08-D/B"), ("C", "DEC08-B/C"), ("D", "DEC08-C/C")):
            assert entries["points"][name] == runs[key][metric] == cases[name][metric]
        points = list(entries["points"].values())
        changes = list(entries["deltas"].values())
        assert all(x - y == delta for x, y, delta in zip(points[1:], points[:-1], changes))
        assert sum(changes) == entries["total"] == points[-1] - points[0] and entries["residual"] == 0
    e = read("DEC08-E_study_audit.json")
    assert (e["naive_counts"]["all"]["parity_F"], e["naive_counts"]["all"]["eig_F"]) == (18, 10)
    assert [e["tune_counts"]["bias_parity_tune"][k]["strict_pass"] for k in ("nm5", "grad9")] == [4, 7]
    gauge = read("DEC08-E_gauge_audit.json")["synthetic"]["coarse_covariance"]
    keys = ("H_covariance_max", "G_covariance_max", "H_biased_rephasing_max", "G_biased_rephasing_max")
    assert gauge and max(row[k] for row in gauge for k in keys) < 1e-10
    f = read("DEC08-F_phase_bridge_audit.json")
    assert f["outcome"] == "B" and not f["execution_maps_frozen"]
    idle = read("DEC08-G_spectral_audit.json")
    f0 = idle["F0_GHz"]
    record = read("DEC08-H_model_receipt.json")
    assert record["F0_GHz"] == f0 and record["nominal_period_ns"] == 1 / f0
    h = read("DEC08-H_idle_error_budget.json")
    assert len(h["curve_budgets"]) == 36
    assert sum(r["status"] == "bracketed" for r in h["curve_budgets"]) == 18
    assert max(v["max_abs_difference"] for v in h["validation"].values()) < 1e-12
    for row in h["curve_budgets"]:
        alpha = idle["flux_fit_and_adequacy"][row["axis"]]["alpha_GHz_per_fraction"]
        mean, t = row["mean_fraction"], row["duration_ns"]
        frequency = math.hypot(f0, 2 * alpha * mean)
        derivative = 4 * alpha**2 * mean / frequency
        axis_derivative = 2 * alpha * f0 / frequency**2
        coeff = (2/3) * ((math.pi*t*derivative)**2 + (math.sin(math.pi*t*frequency)*axis_derivative)**2)
        assert math.isclose(math.sqrt(row["target_infidelity"] / coeff), row["weak_estimate_RMS"]["fraction"])
        assert 8 * row["support_cap_RMS"]["fraction"] + abs(mean) <= 1e-4 + 1e-18
        if row["status"] == "bracketed":
            assert row["absolute_residual"] <= 1e-11
    noise_receipt = read("DEC08-I_noise_and_idle_audit.json")
    for grid in noise_receipt["generator_variance_and_cutoff_grids"].values():
        n = grid["n"]
        exact = math.fsum(1/k for k in range(1, (n+1)//2)) + 1/(4*(n//2))
        assert math.isclose(exact, grid["dynamic_variance_per_A_squared"], rel_tol=1e-14)
        assert math.isclose(math.log(grid["first_bin_Hz"]/.01), grid["static_variance_per_A_squared"])
    mitigation = noise_receipt["generator_variance_and_cutoff_grids"]["mitigation"]
    assert all(bins == [0.0] for bins in mitigation["removed_bin_frequencies_Hz"].values())
    pulse = read("DEC08-I_pulse_endpoints_audit.json")["endpoints"][17]
    j = read("DEC08-J_availability.json")
    assert j["outcome"].startswith("B_")
    assert all(pulse[k] == v for k, v in j["candidate_saved_fields"].items())


def table(header, rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in
                     [header, ["---"] * len(header), *rows])


def table_sections(runs):
    pulses = read("DEC08-B_pulse_inputs.json")
    waveforms = []
    for case in "BC":
        opts = pulses["cases"][case]
        params = opts["saved_params"]
        for tone, carrier in zip("LMH", opts["absolute_carriers_GHz"]):
            waveforms.append([case, tone, *(str(params[f"{x}_{tone}"]) for x in ("a1", "delta", "phi")), str(carrier)])

    endpoints = [runs[f"DEC08-B/{c}"] for c in "BC"]
    names = (("Strict fidelity", "F"), ("Virtual-Z fidelity", "F_vz"),
             ("Worst-input final leakage", "worst_final_leakage"), ("Mean final leakage", "mean_final_leakage"),
             ("Target-relative phase (rad)", "relative_logical_phase_rad"),
             ("Isometry max entrywise defect", "isometry_max_element"))
    metrics = [[label, *(str(r[key]) for r in endpoints)] for label, key in names]
    for i, label in enumerate(("Transfer 0→1", "Transfer 1→0")):
        metrics.append([label, *(str(r["transfers_0_to_1_1_to_0"][i]) for r in endpoints)])

    d = read("DEC08-D_comparison.json")["telescoping"]
    proto = ("56 midpoint / 0.01 ns", "56 CFM4 / 0.005 ns", "80 CFM4 / 0.005 ns", "80 CFM4 / 0.0025 ns")
    four = [[symbol, method, *(str(d[m]["points"][symbol]) for m in d)] for symbol, method in zip("ABCD", proto)]
    deltas = [[label, *(f"{row['deltas'][k]:+.10e}" for k in ("integrator", "truncation", "timestep")),
               f"{row['total']:+.10e}", str(row["residual"])]
              for label, row in zip(("Strict F", "Virtual-Z F", "Worst leakage"), d.values())]

    budgets = read("DEC08-H_idle_error_budget.json")["curve_budgets"]
    lookup = {(r["duration_ns"], r["target_fidelity"], r["axis"], r["mean_fraction"]): r for r in budgets}
    cases = [("dphi", 0.0), ("dtheta", 0.0), ("dtheta", 1e-5)]
    labels = ("20 ns", "100 ns", "200 ns", "1 µs", "5 µs", "10 µs")
    budget_rows = []
    for t, label in zip((20, 100, 200, 1000, 5000, 10000), labels):
        for target in (.999, .9999):
            cells = []
            for axis, mean in cases:
                row = lookup[t, target, axis, mean]
                value = row.get("first_crossing_RMS")
                cells.append(f'{value["millionths"]:.6g}' if value else "Unbracketed")
            budget_rows.append([label, str(target), *cells])
    return {
        "B_WAVEFORMS": table(["Case", "Tone", "Peak (MHz)", "Saved detuning (MHz)", "Phase (rad)", "Absolute carrier (GHz)"], waveforms),
        "B_ENDPOINTS": table(["Metric", "B · Spectroscopy-calibrated", "C · Frozen nm5"], metrics),
        "D_ENDPOINTS": table(["Point", "Numerical setting", "Strict F", "Virtual-Z F", "Worst final leakage"], four),
        "D_DELTAS": table(["Quantity", "B − A", "C − B", "D − C", "D − A", "Closure residual"], deltas),
        "H_BUDGETS": table(["Idle", "Target fidelity", "Protected phi", "Protected theta", "Offset theta"], budget_rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-tables", action="store_true")
    args = parser.parse_args()
    runs = checked_runs()
    check_saved_summaries(runs)
    path = BASE / "REPORT.md"
    report = path.read_text()
    for marker, content in table_sections(runs).items():
        pattern = rf"(<!-- BEGIN {marker} -->\n)(.*?)(<!-- END {marker} -->)"
        report, count = re.subn(pattern, lambda match: match[1] + "\n" + content + "\n\n" + match[3],
                                report, flags=re.S)
        assert count == 1, marker
    if args.write_tables:
        path.write_text(report)
    else:
        assert report == path.read_text(), "a generated table differs from its evidence"
    print("Verified all four driven results, matched differences, saved audits and generated tables")


if __name__ == "__main__":
    main()
