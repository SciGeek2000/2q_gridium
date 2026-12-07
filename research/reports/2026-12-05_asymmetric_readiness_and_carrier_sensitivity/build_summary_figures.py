"""Plot packaged, authenticated measurements and published comparison models."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "evidence/carrier_results.json").read_text())
PRE = json.loads((ROOT / "evidence/preregistrations.json").read_text())
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
CASES = DATA["cases"]
TARGET = 0.999
COLORS = {"L": "#146b8c", "M": "#317959", "H": "#a34235"}

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 125, "savefig.dpi": 165,
})


def save(fig, name):
    fig.savefig(FIG / name, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def fidelity_axis(ax):
    ax.axhline(TARGET, color="#444444", lw=1, linestyle=(0, (4, 3)),
               label="Strict target 0.999", zorder=1)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.set_ylabel("Strict lab-frame fidelity")
    ax.grid(axis="y", color="#e1e4e8", lw=0.7)
    ax.set_axisbelow(True)


def independent():
    fig, ax = plt.subplots(figsize=(7.1, 4.0), layout="constrained")
    fidelity_axis(ax)
    for tone, label, marker in (("L", "low", "o"), ("M", "middle", "s"), ("H", "high", "^")):
        values = [CASES[f"{label}_{side}"]["F"] for side in ("minus", "plus")]
        ax.scatter([-100, 100], values, s=33, marker=marker, color=COLORS[tone],
                   edgecolor="white", lw=0.6, label=f"{tone} measured", zorder=5)
    coeff = PRE["DEC05-G"]["predictions"]["F"]
    domain = np.linspace(-100, 100, 201)
    x = domain / 1000
    ax.plot(domain, coeff["c"] + coeff["b"] * x + coeff["a"] * x**2,
            linestyle=":", color=COLORS["H"], alpha=0.9, label="H quadratic interpolation")
    ax.scatter(0, CASES["nominal"]["F"], marker="D", s=40, color="#202c39",
               label="Nominal measured", zorder=6)
    ax.scatter(50, CASES["high_plus_50kHz"]["F"], marker="^", s=80,
               facecolor="white", edgecolor=COLORS["H"], lw=1.25,
               label="H +50 kHz measured", zorder=7)
    ax.set(xlabel="Single-carrier offset (kHz)", xlim=(-120, 120), ylim=(0.9970, 1.00005),
           title="Independent carrier response")
    ax.set_xticks([-100, -50, 0, 50, 100])
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, fontsize=8)
    save(fig, "01_independent_carriers.png")


def correlated():
    fig, ax = plt.subplots(figsize=(7.1, 3.9), layout="constrained")
    fidelity_axis(ax)
    pairs = ["MH", "LH", "LM"]
    for k, key in enumerate(pairs):
        r = DATA["additive_comparisons"][key]["F"]
        ax.plot([k, k], [r["additive"], r["joint"]], color="#a4aeb7", lw=1.2)
        ax.scatter(k, r["joint"], color="#146b8c", s=59, zorder=4,
                   label="Measured joint" if k == 0 else None)
        ax.scatter(k, r["additive"], color="#a34235", marker="x", s=59, zorder=4,
                   label="Additive prediction" if k == 0 else None)
    ax.axhline(CASES["nominal"]["F"], color="#596775", linestyle=":", label="Nominal measured")
    ax.set_xticks(range(3), ["M/H\nClosure unchanged", "L/H\nClosure unchanged", "L/M\nClosure +200 kHz"])
    ax.set(title="Correlated carrier shifts of +100 kHz per tone", xlim=(-0.4, 2.4), ylim=(0.9971, 1.00015))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, frameon=False, fontsize=8)
    save(fig, "02_correlated_compensation.png")


def curvature():
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(7.4, 3.4), layout="constrained",
                                  gridspec_kw={"width_ratios": [1, 1.05]})
    row = DATA["curvature_surrogate"]
    mat = np.asarray(row["matrix_LMH_per_MHz2"])
    eigen = np.asarray([x["eigenvalue_per_MHz2"] for x in row["coordinate_eigensystem"]])
    np.testing.assert_allclose(np.linalg.eigvalsh(mat), eigen, rtol=0, atol=1e-13)
    lim = np.max(np.abs(mat))
    ax.imshow(mat, norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), cmap="RdBu_r")
    ax.set_xticks(range(3), ["L", "M", "H"])
    ax.set_yticks(range(3), ["L", "M", "H"])
    ax.set_title("Carrier basis (MHz⁻²)")
    for i, j in np.ndindex(mat.shape):
        ax.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center",
                color="white" if abs(mat[i, j]) > 0.67 * lim else "#202c39")
    bar.axvline(0, color="#333333", lw=0.8)
    bar.barh(range(3), eigen, color=["#154b69", "#4d849e", "#a34235"], height=0.49)
    bar.set_yticks(range(3), ["Mode 1", "Mode 2", "Mode 3"])
    bar.invert_yaxis()
    bar.set(xlabel="Eigenvalue (MHz⁻²)", title="Surrogate spectrum", xlim=(-0.64, 0.15))
    for i, x in enumerate(eigen):
        bar.text(x - 0.017 if x < 0 else x + 0.013, i, f"{x:+.3f}",
                 ha="right" if x < 0 else "left", va="center", fontsize=9)
    bar.grid(axis="x", color="#e1e4e8", lw=0.7)
    bar.set_axisbelow(True)
    fig.suptitle("Finite-interval frequency curvature", fontweight="bold")
    save(fig, "03_frequency_curvature.png")


if __name__ == "__main__":
    independent()
    correlated()
    curvature()
