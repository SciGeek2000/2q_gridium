"""Rebuild selected gauge, idle and flux reconstruction diagnostics from pinned Git inputs."""
import hashlib
import io
from pathlib import Path
import subprocess

import numpy as np

from verify_results import read

ROOT = Path(__file__).resolve().parents[3]
ASYM = "Figures/ThreeToneGate/asym"
PROVENANCE = read("provenance.json")


def load(point):
    path = f"{ASYM}/bias_k320_p{point:02}.npz"
    pin = PROVENANCE["packages"]["E"]["research_pin"]
    expected = PROVENANCE["tracked_source_hashes_at_research_pins"]["E"]["tracked_files"][path]
    data = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{pin}:{path}"])
    assert hashlib.sha256(data).hexdigest() == expected["sha256"]
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return tuple(archive[k] for k in ("E", "G", "S"))


def project(s, values):
    h = (s * values) @ s.conj().T
    return (h + h.conj().T) / 2


def verify():
    points = {p: load(p) for p in (0, 5, 9, 10, 11, 12)}
    e0, _, _ = points[0]
    idle = read("DEC08-G_spectral_audit.json")
    assert e0[1] - e0[0] == idle["F0_GHz"]
    for axis, p in (("dphi", 5), ("dtheta", 9)):
        e, _, s = points[p]
        projected = project(s[:2], e-e[0])
        alpha = idle["flux_fit_and_adequacy"][axis]["alpha_GHz_per_fraction"]
        np.testing.assert_allclose(abs(projected[0, 1]) / 1e-4, alpha, rtol=1e-13)

    e, g, s = points[9]
    n = len(e)
    left = np.exp(1j * np.arange(n)*.37)
    right = np.exp(-1j * np.arange(n)*.61)
    original = project(s, e-e[0])
    rotate = lambda a, p: p.conj()[:, None] * a * p[None, :]
    both = left.conj()[:, None] * s * right[None, :]
    np.testing.assert_allclose(project(both, e-e[0]), rotate(original, left), atol=1e-12, rtol=0)
    np.testing.assert_allclose(both @ rotate(g, right) @ both.conj().T,
                               rotate(s @ g @ s.conj().T, left), atol=1e-12, rtol=0)
    gram = s[:2] @ s[:2].conj().T - np.eye(2)
    assert abs(np.linalg.norm(gram, ord=2) - 1.2523e-9) < 1e-13

    coords = 2*np.pi*np.array([1e-4, 1e-3, 3e-3, .01])
    design = np.stack([np.cos(coords)-1, np.sin(coords)], axis=1)
    eye = np.eye(56)
    reconstructed = {}
    for kind in ("absolute", "ground", "polar"):
        matrices = []
        for p in (0, 9, 10, 11, 12):
            en, _, overlap = points[p]
            if kind == "polar":
                u, _, vh = np.linalg.svd(overlap, full_matrices=False)
                overlap = u @ vh
            vals = en if kind == "absolute" else en-en[0]
            full = project(overlap, vals)[:56, :56]
            matrices.append(full if kind == "absolute" else full + en[0]*eye)
        drift = np.stack(matrices[1:]) - matrices[0]
        coef = np.linalg.lstsq(design, drift.reshape(4, -1), rcond=None)[0].reshape(2, 56, 56)
        reconstructed[kind] = matrices[0] + np.einsum("i,ijk->jk", design[-1], coef)

    ground = read("DEC08-I_static_audit.json")["fitted_theta_peak_0p01_comparison"]
    for mode, other in (("ground", "ground_restored"), ("polar", "polar80_restored")):
        diff = reconstructed["absolute"] - reconstructed[mode]
        centered = diff - np.trace(diff)*eye / 56
        expected = ground[f"absolute_minus_{other}"]
        np.testing.assert_allclose(np.linalg.norm(centered, ord=2), expected["traceless"]["spectral"],
                                   atol=1e-10, rtol=0)
        np.testing.assert_allclose(abs(diff[:2, 2:]).max(), expected["logical_to_nonlogical"]["max_entry"],
                                   atol=1e-10, rtol=0)
    print("Verified the pinned matrices, gauge covariance, logical idle constants and flux-origin differences")


if __name__ == "__main__":
    verify()
