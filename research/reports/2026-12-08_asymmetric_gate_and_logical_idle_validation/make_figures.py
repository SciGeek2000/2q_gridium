"""Render six figures from the committed DEC08 numerical summaries."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
COLORS = ("#2166AC", "#09786E", "#BA4C2C")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "axes.labelcolor": "#202834", "axes.edgecolor": "#536170", "text.color": "#202834",
    "grid.color": "#DBE2E8", "grid.linewidth": .7, "savefig.dpi": 210,
})


def read(filename):
    return json.loads((BASE / "evidence" / filename).read_text())


def save(fig, name):
    (BASE / "figures").mkdir(exist_ok=True)
    fig.savefig(BASE / "figures" / f"{name}.png", facecolor="white")
    plt.close(fig)


def gate():
    runs = read("independent_runs.json")["runs"]
    rows = [runs[f"DEC08-B/{case}"]["saved_result"] for case in "BC"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), layout="constrained")
    for ax, values, label in (
        (axes[0], [1-row["F"] for row in rows], "Strict infidelity"),
        (axes[1], [row["worst_final_leakage"] for row in rows], "Worst-input final leakage"),
    ):
        ax.bar([0, 1], values, color=COLORS[:2], width=.49)
        ax.set(yscale="log", xticks=[0, 1], xticklabels=["Spectroscopy\ncalibrated", "Frozen nm5"],
               ylabel=label, ylim=(1e-5, .06))
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        for idx, val in enumerate(values):
            ax.text(idx, 1.22*val, f"{val:.3g}", ha="center", va="bottom")
    axes[0].axhline(.001, color="#657284", linestyle="--", linewidth=1)
    axes[0].text(1.44, .0011, "0.999 fidelity", ha="right", fontsize=8)
    fig.suptitle("Independent fitted-device validation · k320/80 · 200 ns")
    save(fig, "01_fitted_gate")


def truncation():
    info = read("DEC08-D_comparison.json")["telescoping"]
    labels = ["56 midpoint\n0.010 ns", "56 CFM4\n0.005 ns", "80 CFM4\n0.005 ns", "80 CFM4\n0.0025 ns"]
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.2), sharex=True, layout="constrained")
    for ax, key, mult, offset, limits, ylabel in (
        (axes[0], "F", 1e6, 1, (35, 143), "Strict infidelity (×10⁻⁶)"),
        (axes[1], "worst_final_leakage", 1e6, 0, (23, 36.5), "Worst-input leakage (×10⁻⁶)"),
    ):
        values = [mult * abs(info[key]["points"][k] - offset) for k in "ABCD"]
        ax.plot(range(4), values, color=COLORS[0], marker="o", linewidth=2)
        ax.set(ylabel=ylabel, ylim=limits, xlim=(-.25, 3.25))
        ax.grid(axis="y")
        for idx, val in enumerate(values):
            ax.annotate(f"{val:.5f}", (idx, val), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8)
    axes[1].set(xticks=range(4), xticklabels=labels)
    fig.suptitle("Frozen nm5 gate · matched final-level and timestep comparisons")
    save(fig, "02_numerical_comparison")


def spectra():
    audit = read("DEC08-G_spectral_audit.json")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7), sharey=True, layout="constrained")
    for ax, bias, title, clr in zip(axes, ("dphi", "dtheta"), ("Phi", "Theta"), COLORS):
        f0 = audit["F0_GHz"]
        spec = audit["flux_fit_and_adequacy"][bias]
        alpha = spec["alpha_GHz_per_fraction"]
        points = [r for r in audit["coarse"] if r["fractions"][bias] > 0
                  and sum(value != 0 for value in r["fractions"].values()) == 1]
        x = np.geomspace(1e-4, .01, 150)
        ax.plot(x * 1e6, 1e6 * np.hypot(f0, 2*alpha*x), color=clr, label="Leading model")
        for ok, marker in ((True, "o"), (False, "x")):
            subset = [r for r in points if r["all_adequacy_checks_pass"] == ok]
            ax.scatter([1e6*r["fractions"][bias] for r in subset],
                       [1e6*r["raw_logical_split_GHz"] for r in subset],
                       color="#273548", marker=marker, s=37, zorder=3,
                       label="Saved split · joint pass" if ok else "Saved split · joint fail")
        ax.axhline(f0*1e6, color="#697A8D", linestyle=":", linewidth=1)
        ax.set(xscale="log", yscale="log", title=title,
               xlabel="Positive static offset (millionths of a period)")
        ax.grid(axis="y")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    axes[0].set_ylabel("Logical splitting (kHz)")
    fig.suptitle("Saved k320 spectra and leading single-axis model")
    save(fig, "03_flux_splitting")


def budgets():
    rows = read("DEC08-H_idle_error_budget.json")["curve_budgets"]
    curves = (("dphi", 0., "Protected phi"), ("dtheta", 0., "Protected theta"),
              ("dtheta", 1e-5, "Offset theta"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True, layout="constrained")
    for ax, target in zip(axes, (.999, .9999)):
        for (axis, mean, title), color, factor in zip(curves, COLORS, (.965, 1.0, 1.035)):
            subset = sorted([r for r in rows if
                             (r["axis"], r["mean_fraction"], r["target_fidelity"]) == (axis, mean, target)],
                            key=lambda row: row["duration_ns"])
            x = [factor * r["duration_ns"]/1000 for r in subset]
            y = [r.get("first_crossing_RMS", {}).get("millionths", np.nan) for r in subset]
            ax.plot(x, y, marker="o", color=color, linewidth=1.25, label=title)
            missing_x = [xx for xx, yy in zip(x, y) if np.isnan(yy)]
            cap = subset[0]["support_cap_RMS"]["millionths"]
            ax.scatter(missing_x, [cap] * len(missing_x), facecolors="none", edgecolors=color,
                       marker="^", s=53)
        ax.set(xscale="log", yscale="log", title=f"Target fidelity {target}", xlabel="Idle duration (µs)",
               ylim=(.23, 18), xticks=[.02, .1, .2, 1, 5, 10], xticklabels=[".02", ".1", ".2", "1", "5", "10"])
        ax.grid(axis="y", which="both")
    axes[0].set_ylabel("RMS flux (millionths of a period)")
    axes[1].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("Conditional single-axis budgets · open triangles mark unbracketed caps")
    save(fig, "04_flux_noise_budget")


def revival():
    rows = read("DEC08-H_idle_error_budget.json")["revival_rows"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9), layout="constrained")
    for ax, axis, title in zip(axes, ("dphi", "dtheta"), ("Phi", "Theta")):
        for rms, color in zip((.1, 1, 10), COLORS):
            matching = [r for r in rows if r["axis"] == axis and np.isclose(r["RMS"]["millionths"], rms)]
            ax.semilogy([r["offset_from_nominal_revival_ns"] for r in matching],
                        [r["exact_infidelity_192"] for r in matching], marker="o", markersize=4,
                        color=color, label=f"{rms:g}")
        ax.axvline(0, color="#697A8D", linestyle=":", linewidth=1)
        ax.set(title=title, xlabel="Offset from nominal revival (ns)", ylabel="Average infidelity",
               xticks=[-500, -200, 0, 200, 500])
        ax.grid(axis="y")
        ax.legend(title="RMS (millionths)", loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("Exact ensemble error near the 8.587566 µs protected revival")
    save(fig, "05_idle_revival")


def origin():
    peak = read("DEC08-I_static_audit.json")["fitted_theta_peak_0p01_comparison"]
    stats = (("traceless", "spectral", "Traceless\nspectral norm"),
             ("logical_to_nonlogical", "max_entry", "Largest logical-to-\nnonlogical entry"))
    fig, ax = plt.subplots(figsize=(8.8, 3.6), layout="constrained")
    for i, (key, label, color) in enumerate(zip(
        ("absolute_minus_ground_restored", "absolute_minus_polar80_restored"),
        ("Absolute vs ground-restored", "Absolute vs polar-80"), COLORS
    )):
        row = peak[key]
        x = np.arange(len(stats)) + (i-.5)*.26
        values = [row[k][field]*1000 for k, field, _ in stats]
        ax.bar(x, values, width=.26, color=color, label=label)
        for xx, val in zip(x, values):
            ax.annotate(f"{val:.4g}", (xx, val), textcoords="offset points", xytext=(0, 4),
                        ha="center", color=color)
    ax.set(yscale="log", ylabel="Operator difference (MHz)", ylim=(.4, 90),
           xticks=list(range(len(stats))), xticklabels=[label for _, _, label in stats])
    ax.grid(axis="y", which="both")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.set_title("Reconstructed 56-level theta operator at a 0.01-period offset")
    save(fig, "06_energy_origin")


if __name__ == "__main__":
    gate()
    truncation()
    spectra()
    budgets()
    revival()
    origin()
