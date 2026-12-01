"""Gridium4Mode eigenstates in a form suitable for overlap tracking.

A solved point keeps the Stage-1 vectors ``V`` (theta1 charge x theta2/theta3
grids) and the Stage-2 vectors ``W`` (kept Stage-1 states x theta4 Fock
states).  The physical final state s is

    |s> = sum_{a,m} W[a*N4 + m, s] V[:, a] (x) |m; f4>,

where |m; f4> is the theta4 Fock state of width f4 (theta4 = f4 (a + a^+)).

Overlaps between two points on the same Stage-1 grid are therefore

    <s|t> = sum W_A^*[a m s] (V_A^+ V_B)[a b] S4[m n] W_B[b n t],

with S4 the overlap of Fock states of the two (generally different) widths.
The full Stage-1 x N4 vector is never formed.

Capacitive imperfections are parametrised by ``cK = 1/eC`` and ``cp = 1/eP``
(the paper's 1/eps_K and 1/eps_p), so that ``cK = 0`` (no cross-KITE
capacitance) is reachable exactly.  ``cp`` must stay positive: node 4 has no
other capacitance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from Circuit_Objs.qchard_gridium_netlist import Gridium4Mode


#keys of Gridium4Mode that are physical (everything else is a cutoff)
PHYSICAL_KEYS = ('EJ', 'EC', 'EL', 'ELK', 'EJS', 'ECS', 'eps_J', 'eps_LK',
                 'ng', 'phi_ext', 'theta_ext')
CUTOFF_KEYS = ('n1max', 'N2', 'L2', 'N3', 'L3', 'N4', 'nkeep')


def with_caps(physics, cK, cp):
    """Return Gridium4Mode physical kwargs with eC = 1/cK and eP = 1/cp."""
    if cp <= 0:
        raise ValueError('cp = 1/eP must be positive (node 4 needs a capacitance).')
    if cK < 0:
        raise ValueError('cK = 1/eC must be non-negative.')
    base = {k: physics[k] for k in PHYSICAL_KEYS if k in physics}
    base['eC'] = np.inf if cK == 0 else 1.0 / cK
    base['eP'] = 1.0 / cp
    return base


def hermite_functions(nmax, x):
    """Normalized harmonic-oscillator eigenfunctions h_0..h_{nmax-1} at x."""
    h = np.zeros((nmax, len(x)))
    h[0] = np.pi ** -0.25 * np.exp(-0.5 * x ** 2)
    if nmax > 1:
        h[1] = np.sqrt(2.0) * x * h[0]
    for n in range(2, nmax):
        h[n] = np.sqrt(2.0 / n) * x * h[n - 1] - np.sqrt((n - 1) / n) * h[n - 2]
    return h


def fock_overlap(n4, f_a, f_b, npts=4001):
    """S[m, n] = <m; f_a | n; f_b> for theta4 Fock states of widths f_a, f_b.

    theta4 = f (a + a^+) = sqrt(2) f X, so the position-space width scale is
    s = sqrt(2) f and psi_m(theta) = h_m(theta / s) / sqrt(s).
    """
    s_a, s_b = np.sqrt(2.0) * f_a, np.sqrt(2.0) * f_b
    span = 12.0 * max(s_a, s_b) * np.sqrt(max(n4, 1))
    x = np.linspace(-span, span, npts)
    dx = x[1] - x[0]
    psi_a = hermite_functions(n4, x / s_a) / np.sqrt(s_a)
    psi_b = hermite_functions(n4, x / s_b) / np.sqrt(s_b)
    return (psi_a * dx) @ psi_b.T


@dataclass
class FourModePoint:
    """One solved Gridium4Mode point with retained eigenvectors."""

    params: dict
    cutoffs: dict
    energies: np.ndarray          #(nlev,) GHz
    V: np.ndarray                 #(D1, nkeep)
    W: np.ndarray                 #(nkeep*N4, nlev)
    f4: float
    parity: np.ndarray            #(nlev,) <s|P|s>, P = full inversion
    grid_phi: np.ndarray          #(nlev, nlev) complex <s|grid_phi|t>
    x2: np.ndarray
    x3: np.ndarray
    cut_info: dict = None         #Stage-1 parity-closed cut record (if used)
    w1: np.ndarray = None         #Stage-1 (theta1, theta2, theta3) energies, GHz
    ho4_GHz: float = None         #bare theta4 oscillator quantum, GHz

    @property
    def nlev(self):
        return len(self.energies)

    @property
    def N4(self):
        return int(self.cutoffs['N4'])

    @property
    def N1(self):
        return 2 * int(self.cutoffs['n1max']) + 1

    @property
    def nkeep(self):
        return self.V.shape[1]

    def W3(self):
        return self.W.reshape(self.nkeep, self.N4, self.nlev)

    def amplitudes(self, states=None):
        """Raw amplitudes A[i3, i2, i1, m, s] (Euclidean, unit-normalized)."""
        states = np.arange(self.nlev) if states is None else np.asarray(states)
        C = self.W3()[:, :, states]                       #(k, N4, ns)
        A = np.einsum('da,ams->dms', self.V, C, optimize=True)
        N3, N2 = len(self.x3), len(self.x2)
        return A.reshape(N3, N2, self.N1, self.N4, len(states))


def _stage1_parity_matrix(V, N3, N2, N1):
    """V^+ P1 V, with P1 = index reversal of (theta3, theta2, n1)."""
    k = V.shape[1]
    PV = V.reshape(N3, N2, N1, k)[::-1, ::-1, ::-1, :].reshape(-1, k)
    return V.conj().T @ PV


def solve_point(params, cutoffs, nlev, degeneracy_GHz=1e-3, **solver_opts):
    """Solve Gridium4Mode at ``params`` (Gridium4Mode physical kwargs).

    ``solver_opts`` are passed to Gridium4Mode (e.g. ``stage1_parity_sectors``).
    """
    model = Gridium4Mode(**params, **{k: cutoffs[k] for k in CUTOFF_KEYS},
                         nlev=nlev, keep_states=True, **solver_opts)
    energies = np.asarray(model.levels(), dtype=float)
    st = model.stage_states
    V, W = st['V'], st['W']
    N3, N2 = len(st['x3']), len(st['x2'])
    N1 = len(st['nvec'])
    k, N4 = st['nkeep'], st['N4']
    Wr = W.reshape(k, N4, -1)

    P_sector = _stage1_parity_matrix(V, N3, N2, N1)
    P4 = (-1.0) ** np.arange(N4)
    Pm = np.einsum('ams,ab,m,bmt->st', Wr.conj(), P_sector, P4, Wr,
                   optimize=True)
    #Near-degenerate pairs (e.g. doublets split by kHz) come out of eigh in an
    #arbitrary basis.  Rotate each such group into parity eigenstates so that
    #every stored state has a definite parity (P commutes with H exactly at
    #the symmetric protected bias).
    Wr = Wr.copy()
    energies = energies.copy()
    start = 0
    for idx in range(1, len(energies) + 1):
        if idx == len(energies) or energies[idx] - energies[idx - 1] > degeneracy_GHz:
            if idx - start > 1:
                block = Pm[start:idx, start:idx]
                _, R = np.linalg.eigh(0.5 * (block + block.conj().T))
                #energy expectation in the rotated basis; keep energy order
                e_rot = np.real(np.einsum('st,s,st->t', R.conj(),
                                          energies[start:idx], R))
                order = np.argsort(e_rot)
                R, e_rot = R[:, order], e_rot[order]
                Wr[:, :, start:idx] = np.einsum('ams,st->amt',
                                                Wr[:, :, start:idx], R)
                energies[start:idx] = e_rot
            start = idx
    parity = np.real(np.einsum('ams,ab,m,bms->s', Wr.conj(), P_sector, P4, Wr,
                               optimize=True))
    G = np.einsum('ams,ab,bmt->st', Wr.conj(), st['grid_phi_sector'], Wr,
                  optimize=True)
    return FourModePoint(
        params=dict(params), cutoffs=dict(cutoffs), energies=energies,
        V=V, W=Wr.reshape(k * N4, -1), f4=st['f4'], parity=parity, grid_phi=G,
        x2=st['x2'], x3=st['x3'], cut_info=model.stage1_cut_info,
        w1=np.asarray(st['w1']),
        ho4_GHz=float(2 * np.sqrt(4 * st['ECm'][3, 3] * 0.5 * st['K'][2, 2])))


def overlap(a: FourModePoint, b: FourModePoint):
    """<a_s | b_t> for all low states of two points on the same grid."""
    for key in ('n1max', 'N2', 'L2', 'N3', 'L3', 'N4'):
        if a.cutoffs[key] != b.cutoffs[key]:
            raise ValueError('Overlap needs identical Stage-1 grids and N4 '
                             '(differs in %s).' % key)
    Vab = a.V.conj().T @ b.V
    S4 = fock_overlap(a.N4, a.f4, b.f4)
    return np.einsum('ams,ab,mn,bnt->st', a.W3().conj(), Vab, S4, b.W3(),
                     optimize=True)
