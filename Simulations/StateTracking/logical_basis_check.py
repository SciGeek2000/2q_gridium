"""Which basis is "logical"?  Comb structure, widths and charge elements.

Three checks, all on the lowest two energy eigenstates |0>, |1> (opposite
inversion parity at the protected bias) and their combinations
|L>, |R> = eigenvectors of the 2x2 grid_phi block (= (|0> +/- |1>)/sqrt2 up to
phases):

1. Comb separation.  If |L> and |R> are GKP codewords they must sit on two
   interleaved sub-combs of the phase coordinate.  Measured by the
   Bhattacharyya overlap B = sum sqrt(p_L p_R) of their phase densities
   (B ~ 0: disjoint combs, B ~ 1: same support).  For the four-mode model the
   density is taken at fixed phi1 (paper SI Note 4: phi1 shifts the comb) and
   B is averaged over phi1 with the state's weight; the phi1-traced value is
   reported too.
2. Widths.  Tooth width of |0> compared with sigma_tooth = (EC / 8 E2J)^(1/4);
   envelope width (spread of tooth weights) compared with
   sigma_env = (pi^2 ES / 2 EL)^(1/4)   (paper Eq. 2 convention EC n^2 + EL phi^2).
3. Charge element.  <0|n|1> directly, and the commutator identity
   <0|[H, phi]|1> = (E0 - E1) <0|phi|1>, which for H = EC n^2 + ... gives
   |<0|n|1>| = f01 |<0|phi|1>| / (2 EC).  In the four-mode model the identity
   reads |<0|v|1>| = f01 |<0|grid_phi|1>| with the velocity operator
   v = i[H, grid_phi] = 8 sum_j (ECm[1, j]/2 + ECm[2, j]) n_j ; a mismatch
   measures truncation error of the projected operators.

Run (repo root):
    OPENBLAS_NUM_THREADS=4 python -m Simulations.StateTracking.logical_basis_check
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sps
from scipy.signal import find_peaks

from Circuit_Objs import qchard_gridium_netlist as net
from Simulations.StateTracking import four_mode_states as fm
from Simulations.StateTracking import ideal_effective as ie
from Simulations.StateTracking import reduced_phase as rp
from Simulations.StateTracking.run_ideal_to_four_mode import (
    CP_MIN, CUTOFF_SETS, _active_physics)


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Figures' / 'StateTracking'


# ------------------------------------------------------------------ helpers

def bhattacharyya(p, q):
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(np.sqrt(p * q)))


def lr_rotation(G2):
    """Eigenvectors of the Hermitian 2x2 grid_phi block (columns: R, L)."""
    B = 0.5 * (G2 + G2.conj().T)
    vals, vecs = np.linalg.eigh(B)
    return vals, vecs


def comb_widths(x, p, spacing=np.pi):
    """Tooth width of the highest tooth and envelope width of tooth weights.

    Teeth are found as peaks at least ``spacing/2`` apart.  Each tooth owns
    the points within spacing/2 of its centre; its weight is the summed
    density there.  Tooth width = r.m.s. width of the highest tooth inside
    that window.  Envelope width = sqrt(sum w_k (c_k - cbar)^2).
    """
    p = p / p.sum()
    dx = x[1] - x[0]
    peaks, _ = find_peaks(p, prominence=0.02 * p.max(),
                          distance=max(1, int(0.5 * spacing / dx)))
    if len(peaks) == 0:
        return dict(n_teeth=0)
    centres, weights, widths = [], [], []
    for k in peaks:
        m = np.abs(x - x[k]) < 0.5 * spacing
        w = p[m].sum()
        c = np.sum(x[m] * p[m]) / w
        centres.append(c)
        weights.append(w)
        widths.append(np.sqrt(np.sum((x[m] - c) ** 2 * p[m]) / w))
    centres, weights, widths = map(np.array, (centres, weights, widths))
    top = int(np.argmax(weights))
    wn = weights / weights.sum()
    cbar = np.sum(wn * centres)
    return dict(
        n_teeth=int(len(peaks)),
        tooth_centres=centres.round(4).tolist(),
        tooth_weights=weights.round(5).tolist(),
        captured_weight=float(weights.sum()),
        tooth_sigma_top=float(widths[top]),
        tooth_sigma_mean=float(np.sum(wn * widths)),
        envelope_sigma=float(np.sqrt(np.sum(wn * (centres - cbar) ** 2))),
        tooth_spacing_median=float(np.median(np.diff(np.sort(centres))))
        if len(centres) > 1 else None)


def predictions(E2J, ES, EC, EL):
    return dict(tooth_sigma=(EC / (8 * E2J)) ** 0.25,
                envelope_sigma=(np.pi ** 2 * ES / (2 * EL)) ** 0.25)


# -------------------------------------------------------------- ideal model

def ideal_case(regime, M=192):
    pp = ie.TABLE_S1_EQ2[regime]
    E, V, x = ie.grid_eigensystem(**pp, nlev=4, M=M)
    h = x[1] - x[0]
    #parity eigenstates in the ground doublet (eigsh basis is arbitrary)
    P = V[::-1, :2].T @ V[:, :2]
    _, R = np.linalg.eigh(0.5 * (P + P.T))
    V2 = V[:, :2] @ R
    par = np.einsum('ns,ns->s', V2, V2[::-1])
    order = np.argsort(-par)               #even first
    V2, par = V2[:, order], par[order]
    e01 = np.real(np.einsum('ns,ns->s', V2, V2))  #norms
    #energies of rotated states (degenerate to ~f01): use <H> via E basis
    C = V[:, :2].T @ V2
    Erot = np.einsum('ks,k,ks->s', C, E[:2], C)
    f01 = abs(Erot[1] - Erot[0])
    phi = sps.diags(x)
    G = V2.T @ (phi @ V2)
    #n = -i d/dx, 4th-order central difference
    N = len(x)
    c1 = 1.0 / (12 * h)
    D1 = sps.diags([c1 * np.ones(N - 2), -8 * c1 * np.ones(N - 1),
                    8 * c1 * np.ones(N - 1), -c1 * np.ones(N - 2)],
                   [-2, -1, 1, 2])
    n01 = abs((V2[:, 0] @ (-1j * (D1 @ V2[:, 1]))))
    vals, rot = lr_rotation(G)
    L = V2 @ rot[:, 1]
    Rr = V2 @ rot[:, 0]
    p0, p1, pL, pR = (np.abs(v) ** 2 for v in (V2[:, 0], V2[:, 1], L, Rr))
    return dict(
        regime=regime, params=pp, f01_MHz=float(f01 * 1e3),
        parity=par.round(5).tolist(),
        abs_phi01=float(abs(G[0, 1])),
        abs_n01=float(n01),
        n01_identity=float(f01 * abs(G[0, 1]) / (2 * pp['EC'])),
        B_01=bhattacharyya(p0, p1), B_LR=bhattacharyya(pL, pR),
        widths_0=comb_widths(x, p0), widths_L=comb_widths(x, pL, 2 * np.pi),
        prediction=predictions(**pp),
        _plot=dict(x=x, p0=p0, p1=p1, pL=pL, pR=pR))


# --------------------------------------------------------- four-mode model

def conditional_psi(point, coeffs, phi1s, phi2):
    """psi[c, k, p, i2, m]: amplitude at (phi1_k, phi2_p, theta2 index, theta4 level).

    ``coeffs`` (nlev, nc) combines energy eigenstates.  theta3 is
    interpolated to phi2 - x2/2 and the theta1 charge is Fourier transformed
    at theta1 = phi1 - phi2 - x2/2 (as in reduced_phase.junction_matrices).
    """
    nvec = np.arange(-int(point.cutoffs['n1max']), int(point.cutoffs['n1max']) + 1)
    x2 = point.x2
    base = [rp.four_mode_charge_on_phi2(point, s, phi2) for s in range(coeffs.shape[0])]
    out = []
    for c in coeffs.T:
        cs = sum(c[s] * base[s] for s in range(len(base)))      #(P, N2, N1, N4)
        per = []
        for phi1 in phi1s:
            th1 = phi1 - phi2[:, None] - 0.5 * x2[None, :]
            ph = np.exp(1j * nvec[None, None, :] * th1[:, :, None])
            per.append(np.einsum('pan,panm->pam', ph, cs, optimize=True))
        out.append(np.array(per))
    return np.array(out)


def four_mode_operators(point):
    """Projected n1, n2, n3, n4, grid_phi, grid_n, velocity in the low states."""
    p = point.params
    ECm, K, _, _ = net._coeffs(p['EJ'], p['EC'], p['EL'], p['ELK'], p['EJS'],
                               p['ECS'], p.get('eps_J', 0.0), p.get('eps_LK', 0.0),
                               eC=p['eC'], eP=p['eP'])
    cut = point.cutoffs
    nvec, _, _, I1 = net._charge_ops(int(cut['n1max']))
    x2, n2, _, I2 = net._grid_ops(int(cut['N2']), float(cut['L2']))
    x3, n3, _, I3 = net._grid_ops(int(cut['N3']), float(cut['L3']))

    def kron3(A, B, C):
        return sps.kron(sps.kron(C, B, format='csr'), A, format='csr')

    V = point.V
    W3 = point.W3()
    N4 = point.N4

    def sector(op):
        return V.conj().T @ (op @ V)

    def low(sector_op):
        return np.einsum('ams,ab,bmt->st', W3.conj(), sector_op, W3, optimize=True)

    a = np.diag(np.sqrt(np.arange(1, N4)), 1)
    g4 = 1.0 / (2 * point.f4)
    n4 = 1j * g4 * (a.T - a)
    n4_low = np.einsum('ams,mn,ant->st', W3.conj(), n4, W3, optimize=True)
    ops = dict(
        n1=low(sector(kron3(sps.diags(nvec), I2, I3))),
        n2=low(sector(kron3(I1, n2, I3))),
        n3=low(sector(kron3(I1, I2, n3))),
        n4=n4_low)
    ops['grid_phi'] = point.grid_phi
    ops['grid_n'] = -ops['n1'] + ops['n3'] + ops['n4']
    #theta-dot_i = i[H, theta_i] = 8 sum_j ECm[i, j] n_j  (H = 4 n^T ECm n)
    names = ('n1', 'n2', 'n3', 'n4')
    vel = sum(8 * (0.5 * ECm[1, j] + ECm[2, j]) * ops[names[j]] for j in range(4))
    ops['velocity'] = vel
    return ops, ECm


def four_mode_case(label, params, cut, nlev=6, nphi1=24, dphi2=0.05,
                   with_density=True):
    t = time.time()
    pt = fm.solve_point(params, cut, nlev)
    solve_s = time.time() - t
    E = pt.energies
    f01 = abs(E[1] - E[0])
    ops, ECm = four_mode_operators(pt)
    G2 = pt.grid_phi[:2, :2]
    vals, rot = lr_rotation(G2)
    res = dict(
        label=label, cutoffs=cut, solve_seconds=solve_s,
        f01_MHz=float(f01 * 1e3), parity=pt.parity[:4].round(5).tolist(),
        abs_grid_phi01=float(abs(G2[0, 1])),
        abs_grid_n01=float(abs(ops['grid_n'][0, 1])),
        abs_grid_n02=float(abs(ops['grid_n'][0, 2])),
        abs_velocity01=float(abs(ops['velocity'][0, 1])),
        velocity_identity_target=float(f01 * abs(G2[0, 1])),
        abs_n_components01={k: float(abs(ops[k][0, 1])) for k in ('n1', 'n2', 'n3', 'n4')},
        LR_block_eigenvalues=vals.round(5).tolist())
    if not with_density:
        return res, None
    umax = pt.x3[-1] + 0.5 * pt.x2[-1]
    phi2 = np.arange(-umax, umax + 1e-9, dphi2)
    phi1s = -np.pi + 2 * np.pi * np.arange(nphi1) / nphi1
    coeffs = np.zeros((2, 4), dtype=complex)
    coeffs[0, 0] = 1.0
    coeffs[1, 1] = 1.0
    coeffs[:, 2] = rot[:, 1]                #L
    coeffs[:, 3] = rot[:, 0]                #R
    psi = conditional_psi(pt, coeffs, phi1s, phi2)        #(4, K, P, N2, N4)
    dens = np.sum(np.abs(psi) ** 2, axis=(3, 4))          #(4, K, P)
    dens /= dens.sum(axis=(1, 2), keepdims=True)
    w = dens[2].sum(axis=1) + dens[3].sum(axis=1)
    w = w / w.sum()
    B_LR = np.array([bhattacharyya(dens[2, k], dens[3, k]) for k in range(nphi1)])
    B_01 = np.array([bhattacharyya(dens[0, k], dens[1, k]) for k in range(nphi1)])
    k0 = int(np.argmin(np.abs(phi1s)))
    tooth = [comb_widths(phi2, dens[0, k]) for k in range(nphi1)]
    wk = dens[0].sum(axis=1)
    wk = wk / wk.sum()
    valid = [k for k in range(nphi1) if tooth[k].get('n_teeth', 0) > 0]
    res.update(
        B_LR_fixed_phi1_weighted=float(np.sum(w * B_LR)),
        B_LR_fixed_phi1=B_LR.round(4).tolist(),
        B_01_fixed_phi1_weighted=float(np.sum(w * B_01)),
        B_LR_traced=bhattacharyya(dens[2].sum(0), dens[3].sum(0)),
        B_01_traced=bhattacharyya(dens[0].sum(0), dens[1].sum(0)),
        phi1=phi1s.round(4).tolist(), phi1_weight=w.round(4).tolist(),
        widths_0_phi1_0=tooth[k0],
        widths_L_phi1_0=comb_widths(phi2, dens[2, k0], 2 * np.pi),
        tooth_sigma_0_weighted=float(sum(wk[k] * tooth[k]['tooth_sigma_mean'] for k in valid)
                                     / sum(wk[k] for k in valid)),
        envelope_sigma_0_weighted=float(sum(wk[k] * tooth[k]['envelope_sigma'] for k in valid)
                                        / sum(wk[k] for k in valid)),
        widths_0_traced=comb_widths(phi2, dens[0].sum(0)))
    return res, dict(phi2=phi2, phi1=phi1s, dens=dens, k0=k0)


# --------------------------------------------------------------------- plot

def plot(ideal, fourmode, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = [('ideal Eq. 2, Table S1 (d)', ideal['d'], None)]
    rows += [(r['label'], r, d) for r, d in fourmode if d is not None]
    fig, axes = plt.subplots(len(rows), 3, figsize=(17, 3.6 * len(rows)),
                             squeeze=False)
    for i, (label, r, d) in enumerate(rows):
        if d is None:
            pl = r['_plot']
            x = pl['x']
            dx = x[1] - x[0]
            series = [(pl['p0'], pl['p1']), (pl['pL'], pl['pR'])]
            xl = r'$\varphi$ (rad)'
            sub = ''
        else:
            x = d['phi2']
            dx = x[1] - x[0]
            k0 = d['k0']
            series = [(d['dens'][0, k0], d['dens'][1, k0]),
                      (d['dens'][2, k0], d['dens'][3, k0])]
            xl = r'$\varphi_2 = \theta_3 + \theta_2/2$ (rad), at $\varphi_1 = 0$'
            sub = r' at $\varphi_1=0$'
        for j, ((pa, pb), names, B) in enumerate(zip(
                series, ((r'$|0\rangle$ (even)', r'$|1\rangle$ (odd)'),
                         (r'$|L\rangle$', r'$|R\rangle$')),
                (('B_01', 'B_01_fixed_phi1_weighted'),
                 ('B_LR', 'B_LR_fixed_phi1_weighted')))):
            ax = axes[i, j]
            ax.plot(x, pa / (pa.sum() * dx), color='C0', lw=1.2, label=names[0])
            ax.plot(x, pb / (pb.sum() * dx), color='C3', lw=1.0, ls='--', label=names[1])
            Bv = r.get(B[0], r.get(B[1]))
            ax.set_title('%s%s\nBhattacharyya overlap B = %.3f' % (label, sub, Bv),
                         fontsize=9)
            ax.set_xlim(-16, 16)
            ax.set_xlabel(xl)
            ax.set_ylabel('probability density (1/rad)')
            ax.legend(fontsize=8, loc='upper right')
        ax = axes[i, 2]
        if d is None:
            ax.axis('off')
            txt = ('f01 = %.3f MHz\n|<0|phi|1>| = %.4f rad\n'
                   '|<0|n|1>| = %.2e (identity %.2e)\n'
                   'tooth sigma = %.3f rad (pred. %.3f)\n'
                   'envelope sigma = %.2f rad (pred. %.2f)'
                   % (r['f01_MHz'], r['abs_phi01'], r['abs_n01'], r['n01_identity'],
                      r['widths_0']['tooth_sigma_mean'], r['prediction']['tooth_sigma'],
                      r['widths_0']['envelope_sigma'], r['prediction']['envelope_sigma']))
            ax.text(0.02, 0.95, txt, va='top', family='monospace', fontsize=9,
                    transform=ax.transAxes)
        else:
            ax.plot(d['phi1'], r['B_LR_fixed_phi1'], 'o-', ms=3, color='C2',
                    label=r'B($|L\rangle,|R\rangle$) at fixed $\varphi_1$')
            ax.plot(d['phi1'], np.array(r['phi1_weight']) * len(d['phi1']), ':',
                    color='0.4', label=r'$\varphi_1$ weight (x N, arb. units)')
            ax.set_ylim(0, 1.6)
            ax.set_xlabel(r'$\varphi_1$ (rad)')
            ax.set_ylabel('overlap (dimensionless)')
            ax.set_title('weighted B = %.3f, traced B = %.3f'
                         % (r['B_LR_fixed_phi1_weighted'], r['B_LR_traced']), fontsize=9)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cutoffs', default='track', choices=sorted(CUTOFF_SETS))
    ap.add_argument('--charge-checks', action='store_true',
                    help='also run ACTIVE at nkeep=160 and default cutoffs (operators only)')
    args = ap.parse_args(argv)

    ideal = {}
    for reg in ('a', 'b', 'c', 'd'):
        r = ideal_case(reg)
        ideal[reg] = r
        print('ideal %s: f01=%.4f MHz |phi01|=%.4f |n01|=%.3e (identity %.3e) '
              'B01=%.3f BLR=%.3f tooth=%.3f(pred %.3f) env=%.2f(pred %.2f) teeth=%d'
              % (reg, r['f01_MHz'], r['abs_phi01'], r['abs_n01'], r['n01_identity'],
                 r['B_01'], r['B_LR'], r['widths_0']['tooth_sigma_mean'],
                 r['prediction']['tooth_sigma'], r['widths_0']['envelope_sigma'],
                 r['prediction']['envelope_sigma'], r['widths_0']['n_teeth']), flush=True)

    active, (cK, cp) = _active_physics()
    cut = CUTOFF_SETS[args.cutoffs]
    cases = [('four-mode S23 limit (regime d)', fm.with_caps(active, 0.0, CP_MIN), cut, True),
             ('four-mode ACTIVE', fm.with_caps(active, cK, cp), cut, True)]
    if args.charge_checks:
        cases += [('four-mode ACTIVE nkeep=160', fm.with_caps(active, cK, cp),
                   dict(cut, nkeep=160), False),
                  ('four-mode ACTIVE default cutoffs', fm.with_caps(active, cK, cp),
                   CUTOFF_SETS['default'], False)]
    fourmode = []
    for label, params, c, dens in cases:
        print('Solving', label, c, flush=True)
        r, d = four_mode_case(label, params, c, with_density=dens)
        fourmode.append((r, d))
        msg = ('  f01=%.4f MHz |G01|=%.4f |grid_n01|=%.3e |grid_n02|=%.3f '
               '|v01|=%.3e target f01*|G01|=%.3e  (%.0f s)'
               % (r['f01_MHz'], r['abs_grid_phi01'], r['abs_grid_n01'], r['abs_grid_n02'],
                  r['abs_velocity01'], r['velocity_identity_target'], r['solve_seconds']))
        print(msg, flush=True)
        if dens:
            print('  B_LR fixed-phi1 weighted=%.3f traced=%.3f | B_01 fixed=%.3f traced=%.3f'
                  % (r['B_LR_fixed_phi1_weighted'], r['B_LR_traced'],
                     r['B_01_fixed_phi1_weighted'], r['B_01_traced']))
            w0 = r['widths_0_phi1_0']
            print('  |0> at phi1=0: teeth=%s tooth sigma=%.3f env sigma=%.2f spacing=%s; '
                  'phi1-weighted tooth=%.3f env=%.2f'
                  % (w0.get('n_teeth'), w0.get('tooth_sigma_mean', np.nan),
                     w0.get('envelope_sigma', np.nan), w0.get('tooth_spacing_median'),
                     r['tooth_sigma_0_weighted'], r['envelope_sigma_0_weighted']), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    stem = 'logical_basis_check'
    out = dict(
        ideal={k: {kk: vv for kk, vv in v.items() if kk != '_plot'} for k, v in ideal.items()},
        four_mode=[r for r, _ in fourmode])
    with (OUT / (stem + '.json')).open('w') as fh:
        json.dump(out, fh, indent=1, default=float)
    plot(ideal, fourmode, OUT / (stem + '.png'))
    print('Wrote', (OUT / (stem + '.png')).relative_to(ROOT))


if __name__ == '__main__':
    main()
