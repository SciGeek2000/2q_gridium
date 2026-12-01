"""Junction J1: compare four-mode states with ideal one-mode Gridium states.

Coordinates (paper Eq. S24, netlist map in qchard_gridium_netlist):

    phi1 = phi_S            = theta1 + theta2 + theta3   (compact)
    phi2 = phi_S - phi_Sig  = theta3 + theta2/2          (= grid_phi)
    phi3 = phi_Delta        = theta2/2                   (environment)

The paper's reduction (SI Note 4, text after Eq. S26) is

    H_approx = EC n2^2 + EL' phi2^2 - ES cos[2 pi (n1+n2)] + E2J cos[2(phi2 - phi1)],

with (n1, phi1) treated as quasi-static.  Each fixed phi1 therefore gives an
ideal GKP problem in phi2 whose comb is shifted by phi1.  Since EJS/ECS = 0.5,
phi1 is spread out, and tracing over it washes the comb out of the phi2
marginal.  So the comparison is made at fixed phi1:

    F_ij = int dphi1 sum_env |<psi_i^{phi1} | Psi_j(phi1, ., env)>|^2,

where psi_i^{phi1} is the i-th eigenfunction of
    EC n^2 + EL phi^2 - ES cos(2 pi n) + E2J cos(2(phi - phi1) + 2 delta),
and env = (phi3, theta4 level).  Ideal eigenvectors are unit-normalized at
every phi1, so the sum over i of F_ij is at most 1 for each four-mode state j.
``delta`` (0 or pi/2) absorbs the theta_ext/2 offset convention of the KITE
coordinate; the caller selects it by the spectral fit.

At phi1 != 0 the ideal 0/1 degeneracy is lifted (codewords stop being mirror
images), so per-state F inside an ideal doublet depends on phi1.  Assignment
is therefore done at the doublet level, with the parity at phi1 = 0 labelling
states inside each doublet.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from Simulations.StateTracking.ideal_effective import grid_eigensystem


def ideal_states_at(paper_params, phi2, nlev, phi1=0.0, delta=0.0):
    """Ideal eigenfunctions with comb shift phi1 - delta, on the grid ``phi2``.

    Returns (Psi[nlev, Nphi2] unit-normalized, energies, parity-or-None).
    Parity under phi -> -phi is returned (and near-degenerate pairs rotated
    to parity eigenstates) only for an unshifted comb.
    """
    shift = phi1 - delta
    energies, vecs, x = grid_eigensystem(**paper_params, nlev=nlev,
                                         shift=shift)
    parity = None
    if abs(np.sin(2 * shift)) < 1e-12:
        vecs = vecs.copy()
        start = 0
        for idx in range(1, nlev + 1):
            if idx == nlev or energies[idx] - energies[idx - 1] > 1e-6:
                if idx - start > 1:
                    block = vecs[:, start:idx]
                    Pb = block.T @ block[::-1, :]
                    _, R = np.linalg.eigh(0.5 * (Pb + Pb.T))
                    vecs[:, start:idx] = block @ R
                start = idx
        parity = np.einsum('ns,ns->s', vecs, vecs[::-1, :])
    Psi = np.array([np.interp(phi2, x, vecs[:, s], left=0.0, right=0.0)
                    for s in range(nlev)])
    Psi /= np.linalg.norm(Psi, axis=1, keepdims=True)
    return Psi, energies, parity


def four_mode_charge_on_phi2(point, state, phi2):
    """c[phi2, i2, n1, m4]: theta3 interpolated to theta3 = phi2 - x2/2.

    Charge-basis amplitude of theta1 kept; (i2, m4) form the environment.
    """
    A = point.amplitudes([state])[..., 0]                    #(N3, N2, N1, N4)
    x2, x3 = point.x2, point.x3
    N3, N2, N1, N4 = A.shape
    out = np.zeros((len(phi2), N2, N1, N4), dtype=complex)
    for i2 in range(N2):
        t3 = phi2 - 0.5 * x2[i2]
        inside = (t3 >= x3[0]) & (t3 <= x3[-1])
        if not np.any(inside):
            continue
        block = A[:, i2].reshape(N3, -1)
        sr = CubicSpline(x3, block.real, axis=0)
        si = CubicSpline(x3, block.imag, axis=0)
        out[inside, i2] = (sr(t3[inside]) + 1j * si(t3[inside])).reshape(
            -1, N1, N4)
    return out


def junction_matrices(point, paper_params, states, nideal, delta=0.0,
                      nphi1=24, dphi2=0.08):
    """Conditional fidelities F[ideal i, four-mode j] (see module doc).

    Also returns phi1-resolved weights and the joint (phi1, phi2) density of
    each four-mode state, for plotting.
    """
    umax = point.x3[-1] + 0.5 * point.x2[-1]
    phi2 = np.arange(-umax, umax + 1e-9, dphi2)
    phi1s = -np.pi + 2 * np.pi * np.arange(nphi1) / nphi1
    nvec = np.arange(-int(point.cutoffs['n1max']),
                     int(point.cutoffs['n1max']) + 1)
    x2 = point.x2

    ideal = [ideal_states_at(paper_params, phi2, nideal, phi1, delta)[0]
             for phi1 in phi1s]
    F = np.zeros((nideal, len(states)))
    F_phi1 = np.zeros((nphi1, nideal, len(states)))
    joint = np.zeros((len(states), nphi1, len(phi2)))
    for col, s in enumerate(states):
        c = four_mode_charge_on_phi2(point, s, phi2)          #(P2, N2, N1, N4)
        total = 0.0
        for k, phi1 in enumerate(phi1s):
            #theta1 = phi1 - phi2 - phi3, phi3 = x2/2
            th1 = phi1 - phi2[:, None] - 0.5 * x2[None, :]   #(P2, N2)
            phase = np.exp(1j * nvec[None, None, :] * th1[:, :, None])
            psi = np.einsum('pan,panm->pam', phase, c, optimize=True)
            dens = np.sum(np.abs(psi) ** 2, axis=(1, 2))
            joint[col, k] = dens
            total += dens.sum()
            proj = np.einsum('ip,pam->iam', ideal[k].conj(), psi,
                             optimize=True)
            F_phi1[k, :, col] = np.sum(np.abs(proj) ** 2, axis=(1, 2))
        F_phi1[:, :, col] /= total
        joint[col] /= total
        F[:, col] = F_phi1[:, :, col].sum(axis=0)
    _, e0, p0 = ideal_states_at(paper_params, phi2, nideal, 0.0, delta)
    return dict(F=F, F_phi1=F_phi1, phi1=phi1s, phi2=phi2, joint=joint,
                ideal_energies=e0, ideal_parity=p0, delta=delta)


def doublet_groups(energies, count, rel=0.05):
    """Group the lowest ``count`` levels into near-degenerate doublets.

    Pairs (2k, 2k+1) are accepted when their splitting is below ``rel`` times
    the gap to the next level; otherwise the level is a singlet.
    """
    e = np.asarray(energies, dtype=float)
    groups, i = [], 0
    while i < count:
        if i + 1 < count and i + 2 <= len(e) - 1:
            split = e[i + 1] - e[i]
            gap = e[i + 2] - e[i + 1]
            if split < rel * gap:
                groups.append((i, i + 1))
                i += 2
                continue
        groups.append((i,))
        i += 1
    return groups
