"""Bounded tests for the ideal -> four-mode adiabatic tracking package."""

from types import SimpleNamespace

import numpy as np

from Simulations.StateTracking import tracking_core as tc
from Simulations.StateTracking.four_mode_states import (
    fock_overlap, hermite_functions, with_caps)


def _two_level_solver(parity=(1, 1)):
    """H(l) = [[l, d], [d, -l]] (avoided) or d=0 with fixed parities (crossing)."""
    delta = 0.05 if parity[0] == parity[1] else 0.0

    def solve(lam):
        H = np.array([[lam, delta], [delta, -lam]])
        e, v = np.linalg.eigh(H)
        if delta == 0.0:
            #eigenvectors are basis states; parity follows the basis state
            p = np.array([parity[int(np.argmax(np.abs(v[:, k])))]
                          for k in range(2)], dtype=float)
        else:
            p = np.array(parity, dtype=float)
        return SimpleNamespace(energies=e, parity=p, vec=v,
                               grid_phi=np.eye(2))
    return solve


def _overlap(a, b):
    return a.vec.conj().T @ b.vec


def test_avoided_crossing_keeps_adiabatic_labels():
    result = tc.track_path(_two_level_solver((1, 1)), _overlap,
                           np.linspace(-1, 1, 41), ntrack=2, log=lambda *_: None)
    E = result.energies()
    assert np.all(E[:, 0] < E[:, 1])          #ground stays ground
    assert not any(s.flagged for s in result.steps)


def test_opposite_parity_levels_cross():
    result = tc.track_path(_two_level_solver((1, -1)), _overlap,
                           np.linspace(-1, 1, 11), ntrack=2, log=lambda *_: None)
    E = result.energies()
    #label 0 starts as the lower level and ends as the upper one (true crossing)
    assert E[0, 0] < E[0, 1] and E[-1, 0] > E[-1, 1]
    P = result.parities()
    assert np.all(P == P[0])


def test_fock_overlap_identity_and_unitarity():
    S = fock_overlap(6, 0.7, 0.7)
    np.testing.assert_allclose(S, np.eye(6), atol=1e-8)
    S2 = fock_overlap(30, 0.7, 0.75)[:6, :6]
    #nearly unitary for a small width change
    assert np.all(np.abs(np.diag(S2)) > 0.95)


def test_hermite_functions_are_orthonormal():
    x = np.linspace(-15, 15, 3001)
    h = hermite_functions(8, x)
    np.testing.assert_allclose((h * (x[1] - x[0])) @ h.T, np.eye(8), atol=1e-8)


def test_with_caps_maps_zero_cross_capacitance_to_infinite_eC():
    p = with_caps(dict(EJ=1, EC=1, EL=1, ELK=1, EJS=1, ECS=1), 0.0, 0.2)
    assert np.isinf(p['eC']) and np.isclose(p['eP'], 5.0)


def test_ideal_grid_solver_matches_idealgridium_convention():
    """grid_levels (paper EL) agrees with IdealGridium (E_L = 2 EL)."""
    from Simulations.StateTracking import ideal_effective as ie
    p = dict(E2J=4.0, ES=3.0, EC=0.5, EL=0.25)
    g = ie.grid_levels(**p, nlev=6)
    q = ie.ideal_from_paper(**p, nlev=6, nlev_lc=200)
    e = np.asarray(q.levels(), dtype=float)
    np.testing.assert_allclose(g[2:] - g[0], e[2:] - e[0], rtol=2e-2)


def test_conditional_fidelity_recovers_a_product_state():
    """A fake four-mode state built as psi_ideal(phi2) x |phi1-free> gives F ~ 1."""
    from Simulations.StateTracking import reduced_phase as rp
    p = dict(E2J=4.0, ES=3.0, EC=0.5, EL=0.25)
    x2 = np.linspace(-6, 6, 41)
    x3 = np.linspace(-14, 14, 141)
    #single theta1 charge state n1 = 0: flat in theta1 -> phi1-independent
    phi2_grid = x3[:, None] + 0.5 * x2[None, :]
    Psi, _, _ = rp.ideal_states_at(p, np.linspace(-20, 20, 4001), 2)
    psi_u = np.interp(phi2_grid, np.linspace(-20, 20, 4001), Psi[0].real)
    env = np.exp(-0.5 * (x2 / 1.5) ** 2)[None, :]
    amp = (psi_u * env)[:, :, None, None]              #(N3, N2, N1=1, N4=1)
    amp = amp / np.linalg.norm(amp)

    class Fake:
        cutoffs = dict(n1max=0)

        def __init__(self):
            self.x2, self.x3 = x2, x3

        def amplitudes(self, states):
            return amp[..., None]

    #ideal ground of the comb shifted by phi1 differs from the unshifted
    #one, so a phi1-independent state only matches at shifts near 0 (mod pi)
    mats = rp.junction_matrices(Fake(), p, [0], 2, nphi1=1)
    assert mats['F'][:, 0].sum() > 0.9
