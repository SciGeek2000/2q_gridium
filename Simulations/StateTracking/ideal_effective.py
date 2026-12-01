"""Effective one-mode (IdealGridium) parameters for a four-mode point.

Conventions
-----------
Paper Eq. 2: H = EC n^2 + EL (phi + phi_ext)^2 - ES cos(2 pi n) + E2J cos(2 phi).
``IdealGridium._hamiltonian_lc`` uses ``0.5 * E_L * (phi + phi_ext)^2``, so

    IdealGridium.E_L = 2 * EL(paper),  E_C = EC,  E_s = ES,  E_2J = E2J.

Paper Table S1 (right side) lists the Eq. 2 fits to the S23 spectra, used here
as starting points.  They were fitted to the phi_ext-dependent spectrum, not to
our single bias point, so a refit to the four-mode S23-limit levels at the
tracking bias is also provided.  E_2J cos(2 phi) is pi-periodic, so the
ideal spectrum at phi_ext = 0 and phi_ext = pi is identical.  We use
phi_ext = 0, which puts the envelope at u = 0, as in the four-mode model at
(phi_ext, theta_ext) = (0, pi).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spsl
from scipy.optimize import least_squares

from Circuit_Objs.qchard_idealgridium import IdealGridium


#paper Table S1 (right side), Eq. 2 parameters [E2J, ES, EC, EL] in GHz
TABLE_S1_EQ2 = {
    'a': dict(E2J=4.29, ES=4.21, EC=0.56, EL=0.41),
    'b': dict(E2J=9.81, ES=4.77, EC=0.48, EL=0.42),
    'c': dict(E2J=9.89, ES=4.53, EC=0.50, EL=0.24),
    'd': dict(E2J=9.89, ES=3.75, EC=0.21, EL=0.11),
}


def ideal_from_paper(E2J, ES, EC, EL, nlev=12, nlev_lc=500):
    """IdealGridium built from paper Eq. 2 parameters (handles the E_L factor 2)."""
    return IdealGridium(E_L=2.0 * EL, E_C=EC, E_s=ES, E_2J=E2J, ng=0.0,
                        nlev=nlev, nlev_lc=nlev_lc, phi_ext=0.0)


def paper_params(qubit):
    return dict(E2J=qubit.E_2J, ES=qubit.E_s, EC=qubit.E_C, EL=0.5 * qubit.E_L)


def grid_eigensystem(E2J, ES, EC, EL, nlev, M=96, umax=60.0, shift=0.0):
    """Eq. 2 eigenpairs on a uniform phase grid (phi_ext = 0, ng = 0).

    With spacing h = 2 pi / M, exp(+-2 pi i n) is an exact shift by +-M grid
    points, so -ES cos(2 pi n) = -(ES/2)(S_M + S_-M).  EC n^2 uses a
    4th-order finite difference.  Same Hamiltonian as IdealGridium (paper
    convention EL phi^2); used only inside the fit for speed.
    """
    nhalf = int(np.ceil(umax / (2 * np.pi))) * M
    x = np.arange(-nhalf, nhalf + 1) * (2 * np.pi / M)
    N, h = len(x), 2 * np.pi / M
    c = EC / (12 * h * h)
    H = sps.diags([-c * np.ones(N - 2), 16 * c * np.ones(N - 1),
                   -30 * c * np.ones(N), 16 * c * np.ones(N - 1),
                   -c * np.ones(N - 2)], [-2, -1, 0, 1, 2]) * (-1.0)
    H = H + sps.diags(EL * x ** 2 + E2J * np.cos(2 * (x - shift)))
    H = H - 0.5 * ES * (sps.eye(N, k=M) + sps.eye(N, k=-M))
    vals, vecs = spsl.eigsh(H.tocsc(), k=nlev, sigma=-(E2J + ES) - 5.0,
                            which='LM')
    order = np.argsort(vals)
    return vals[order], vecs[:, order], x


def grid_levels(E2J, ES, EC, EL, nlev, **kw):
    return grid_eigensystem(E2J, ES, EC, EL, nlev, **kw)[0]


def fit_to_levels(target_GHz, start, levels=(2, 3, 4, 5), delta=0.0,
                  free=('EC', 'EL')):
    """Least-squares fit of selected Eq. 2 parameters to E_k - E_0.

    Defaults: only EC and EL are free (the kinetic/inductive renormalization
    that the S23/S26 factor-of-2 and the parasitic coupling affect), E2J and
    ES stay at ``start`` (Table S1).  The targets are the first two excited
    doublets (levels 2-5); higher four-mode levels include non-GKP
    excitations of the KITE and phase-slip modes that Eq. 2 does not contain.
    Level 1 is excluded (exponentially small splitting).
    """
    target = np.asarray(target_GHz, dtype=float)
    target = target - target[0]
    levels = np.asarray(list(levels))
    nlev = int(levels.max()) + 1
    names = ('E2J', 'ES', 'EC', 'EL')
    free = tuple(free)

    def unpack(logp):
        p = dict(start)
        p.update(zip(free, np.exp(logp)))
        return {k: p[k] for k in names}

    def residual(logp):
        e = grid_levels(**unpack(logp), nlev=nlev, shift=-delta)
        return (e[levels] - e[0]) - target[levels]

    x0 = np.log([start[k] for k in free])
    sol = least_squares(residual, x0, diff_step=1e-3, max_nfev=200)
    return unpack(sol.x), float(np.sqrt(np.mean(sol.fun ** 2)) * 1e3)
