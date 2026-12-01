"""Plot |L>, |R> (and |0>, |1>) in phase, charge and phase space.

|0>, |1>: the two lowest energy eigenstates, rotated inside the (kHz-split)
ground doublet into inversion-parity eigenstates (|0> even, |1> odd).
|L>, |R>: eigenvectors of the 2x2 grid_phi block, i.e. (|0> +/- |1>)/sqrt2
with the relative phase fixed so that <L|grid_phi|R> = 0 and <L|grid_phi|L> > 0.

Figures
-------
ideal model (paper Eq. 2, Table S1 regime d):
    rows |L>, |R>, |0>, |1>; columns phase density, charge density, Wigner
    function W(phi, n).
four-mode model at ACTIVE:
    rows |L>, |R>, |0>, |1>; columns joint (phi1, phi2) density, phi2 density
    at phi1 = 0, and the density of the charge n_grid conjugate to phi2
    (Fourier transform along phi2 at fixed phi1 and environment, summed).

Run (repo root):
    OPENBLAS_NUM_THREADS=4 python -m Simulations.StateTracking.plot_LR_states
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from Simulations.StateTracking import four_mode_states as fm
from Simulations.StateTracking import ideal_effective as ie
from Simulations.StateTracking import reduced_phase as rp
from Simulations.StateTracking.logical_basis_check import comb_widths, lr_rotation
from Simulations.StateTracking.run_ideal_to_four_mode import (
    CP_MIN, CUTOFF_SETS, _active_physics)


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Figures' / 'StateTracking'
NAMES = ('L', 'R', '0', '1')
LABELS = {'L': r'$|L\rangle$', 'R': r'$|R\rangle$',
          '0': r'$|0\rangle$ (even)', '1': r'$|1\rangle$ (odd)'}
COLORS = {'L': 'C0', 'R': 'C3', '0': 'C2', '1': 'C4'}


# ------------------------------------------------------------------ helpers

def charge_weights(n, dens, nmax=8):
    """Weight of the charge density in windows |n - k| < 1/2, k integer."""
    ks = np.arange(-nmax, nmax + 1)
    w = np.array([dens[np.abs(n - k) < 0.5].sum() for k in ks])
    return ks, w / dens.sum()


def wigner(x, psi, xlim=14.0, sub=2, nmax=6.0):
    """W(phi, n) = (1/pi) int dy psi*(phi + y) psi(phi - y) exp(2 i n y)."""
    h = x[1] - x[0]
    keep = np.abs(x) <= xlim + 1e-9
    idx = np.where(keep)[0][::sub]
    K = len(x) // 2 - 1
    K = min(K, int(2 * xlim / h))
    ks = np.arange(-K, K + 1)
    nn = np.linspace(-nmax, nmax, 241)
    W = np.zeros((len(idx), len(nn)))
    E = np.exp(2j * np.outer(ks * h, nn))                  #(2K+1, Nn)
    for r, j in enumerate(idx):
        a, b = j + ks, j - ks
        ok = (a >= 0) & (a < len(x)) & (b >= 0) & (b < len(x))
        prod = np.zeros(len(ks), dtype=complex)
        prod[ok] = np.conj(psi[a[ok]]) * psi[b[ok]]
        W[r] = np.real(prod @ E) * h / np.pi
    return x[idx], nn, W


# -------------------------------------------------------------- ideal model

def ideal_states(regime='d', M=192):
    pp = ie.TABLE_S1_EQ2[regime]
    E, V, x = ie.grid_eigensystem(**pp, nlev=2, M=M)
    h = x[1] - x[0]
    P = V[::-1, :2].T @ V[:, :2]
    _, R = np.linalg.eigh(0.5 * (P + P.T))
    V2 = V[:, :2] @ R
    par = np.einsum('ns,ns->s', V2, V2[::-1])
    V2 = V2[:, np.argsort(-par)]
    G = V2.T @ (x[:, None] * V2)
    _, rot = lr_rotation(G)
    states = {'0': V2[:, 0], '1': V2[:, 1],
              'L': V2 @ rot[:, 1], 'R': V2 @ rot[:, 0]}
    states = {k: v / np.sqrt(np.sum(np.abs(v) ** 2) * h) for k, v in states.items()}
    n = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(len(x), d=h))
    out = {}
    for k, psi in states.items():
        pk = np.abs(np.fft.fftshift(np.fft.fft(psi))) ** 2
        out[k] = dict(psi=psi, p_phi=np.abs(psi) ** 2, p_n=pk / (pk.sum() * (n[1] - n[0])))
    return dict(x=x, n=n, states=out, params=pp,
                phi_expect={k: float(np.sum(x * v['p_phi']) * h) for k, v in out.items()})


def plot_ideal(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    x, n = res['x'], res['n']
    fig, axes = plt.subplots(4, 3, figsize=(16, 14))
    summary = {}
    for i, k in enumerate(NAMES):
        st = res['states'][k]
        ax = axes[i, 0]
        ax.plot(x, st['p_phi'], color=COLORS[k])
        for c in np.arange(-5, 6):
            ax.axvline(np.pi / 2 + 2 * np.pi * c, color='C0', lw=0.4, alpha=0.4)
            ax.axvline(-np.pi / 2 + 2 * np.pi * c, color='C3', lw=0.4, alpha=0.4, ls='--')
        ax.set_xlim(-14, 14)
        ax.set_xlabel(r'$\varphi$ (rad)')
        ax.set_ylabel('probability density (1/rad)')
        ax.set_title('%s: phase density  (<phi> = %+.3f rad)'
                     % (LABELS[k], res['phi_expect'][k]), fontsize=10)

        ax = axes[i, 1]
        ax.plot(n, st['p_n'], color=COLORS[k])
        ks, w = charge_weights(n, st['p_n'])
        summary[k] = dict(charge_weight_even=float(w[ks % 2 == 0].sum()),
                          charge_weight_odd=float(w[ks % 2 == 1].sum()),
                          phase_widths=comb_widths(x, st['p_phi'],
                                                   2 * np.pi if k in 'LR' else np.pi))
        for c in range(-6, 7):
            ax.axvline(c, color='0.6', lw=0.4)
        ax.set_xlim(-6, 6)
        ax.set_xlabel(r'charge $n$ (Cooper pairs)')
        ax.set_ylabel('probability density (1/Cooper pair)')
        ax.set_title('%s: charge density  (weight on even n = %.3f, odd n = %.3f)'
                     % (LABELS[k], summary[k]['charge_weight_even'],
                        summary[k]['charge_weight_odd']), fontsize=10)

        ax = axes[i, 2]
        xw, nn, W = wigner(x, st['psi'])
        vm = np.abs(W).max()
        im = ax.pcolormesh(xw, nn, W.T, cmap='RdBu_r', vmin=-vm, vmax=vm, shading='auto')
        ax.set_xlabel(r'$\varphi$ (rad)')
        ax.set_ylabel(r'$n$ (Cooper pairs)')
        ax.set_title('%s: Wigner function W(phi, n)' % LABELS[k], fontsize=10)
        cb = fig.colorbar(im, ax=ax, fraction=0.046)
        cb.set_label('W (1/rad per Cooper pair)')
    pp = res['params']
    fig.suptitle('Ideal one-mode Gridium (paper Eq. 2, Table S1 (d): E2J=%.2f, ES=%.2f, '
                 'EC=%.2f, EL=%.2f GHz), phi_ext = 0\n'
                 'vertical lines: +pi/2 + 2 pi k (solid, blue) and -pi/2 + 2 pi k '
                 '(dashed, red) in phase; integers in charge'
                 % (pp['E2J'], pp['ES'], pp['EC'], pp['EL']), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return summary


# --------------------------------------------------------- four-mode model

def four_mode_states(label, params, cut, nphi1=24, dphi2=0.05):
    t = time.time()
    pt = fm.solve_point(params, cut, 4)
    G2 = pt.grid_phi[:2, :2]
    _, rot = lr_rotation(G2)
    coeffs = np.zeros((2, 4), dtype=complex)
    coeffs[:, 0] = rot[:, 1]            #L
    coeffs[:, 1] = rot[:, 0]            #R
    coeffs[0, 2] = 1.0                  #0
    coeffs[1, 3] = 1.0                  #1
    umax = pt.x3[-1] + 0.5 * pt.x2[-1]
    phi2 = np.arange(-umax, umax + 1e-9, dphi2)
    phi1 = -np.pi + 2 * np.pi * np.arange(nphi1) / nphi1
    #state by state and phi1 by phi1 (the full 5-D array is several GB)
    nvec = np.arange(-int(cut['n1max']), int(cut['n1max']) + 1)
    x2 = pt.x2
    base = [rp.four_mode_charge_on_phi2(pt, s, phi2) for s in range(2)]
    npad = 2 * len(phi2)
    n = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(npad, d=dphi2))
    joint = np.zeros((4, nphi1, len(phi2)))
    pn = np.zeros((4, npad))
    for c in range(4):
        cs = coeffs[0, c] * base[0] + coeffs[1, c] * base[1]     #(P, N2, N1, N4)
        for k, p1 in enumerate(phi1):
            th1 = p1 - phi2[:, None] - 0.5 * x2[None, :]
            ph = np.exp(1j * nvec[None, None, :] * th1[:, :, None])
            psi = np.einsum('pan,panm->pam', ph, cs, optimize=True)
            joint[c, k] = np.sum(np.abs(psi) ** 2, axis=(1, 2))
            F = np.fft.fft(psi, n=npad, axis=0)
            pn[c] += np.fft.fftshift(np.sum(np.abs(F) ** 2, axis=(1, 2)))
    joint /= joint.sum(axis=(1, 2), keepdims=True) * dphi2 * (phi1[1] - phi1[0])
    pn /= pn.sum(axis=1, keepdims=True) * (n[1] - n[0])
    k0 = int(np.argmin(np.abs(phi1)))
    out = {}
    for i, k in enumerate(NAMES):
        ks, w = charge_weights(n, pn[i])
        cond = joint[i, k0] / joint[i, k0].sum()
        out[k] = dict(
            joint=joint[i], p_phi2_phi1_0=joint[i, k0] / (joint[i, k0].sum() * dphi2),
            p_n=pn[i],
            charge_weight_even=float(w[ks % 2 == 0].sum()),
            charge_weight_odd=float(w[ks % 2 == 1].sum()),
            phase_widths_phi1_0=comb_widths(phi2, cond, 2 * np.pi if k in 'LR' else np.pi),
            phi2_expect_phi1_0=float(np.sum(phi2 * cond)))
    return dict(label=label, cutoffs=cut, phi1=phi1, phi2=phi2, n=n, k0=k0,
                f01_MHz=float((pt.energies[1] - pt.energies[0]) * 1e3),
                abs_G01=float(abs(G2[0, 1])), states=out,
                seconds=time.time() - t)


def plot_four_mode(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    phi1, phi2, n = res['phi1'], res['phi2'], res['n']
    fig, axes = plt.subplots(4, 3, figsize=(16, 14))
    for i, k in enumerate(NAMES):
        st = res['states'][k]
        ax = axes[i, 0]
        im = ax.imshow(st['joint'], origin='lower', aspect='auto', cmap='magma',
                       extent=[phi2[0], phi2[-1], phi1[0], phi1[-1]])
        ax.set_xlim(-14, 14)
        ax.set_xlabel(r'$\varphi_2 = \theta_3 + \theta_2/2$ (rad)')
        ax.set_ylabel(r'$\varphi_1$ (rad)')
        ax.set_title('%s: joint density in (phi1, phi2)' % LABELS[k], fontsize=10)
        cb = fig.colorbar(im, ax=ax, fraction=0.046)
        cb.set_label(r'density (1/rad$^2$)')

        ax = axes[i, 1]
        ax.plot(phi2, st['p_phi2_phi1_0'], color=COLORS[k])
        for c in np.arange(-5, 6):
            ax.axvline(np.pi / 2 + 2 * np.pi * c, color='C0', lw=0.4, alpha=0.4)
            ax.axvline(-np.pi / 2 + 2 * np.pi * c, color='C3', lw=0.4, alpha=0.4, ls='--')
        ax.set_xlim(-14, 14)
        ax.set_xlabel(r'$\varphi_2$ (rad), at $\varphi_1 = 0$')
        ax.set_ylabel('probability density (1/rad)')
        ax.set_title('%s: phi2 density at phi1 = 0  (<phi2> = %+.3f rad)'
                     % (LABELS[k], st['phi2_expect_phi1_0']), fontsize=10)

        ax = axes[i, 2]
        ax.plot(n, st['p_n'], color=COLORS[k])
        for c in range(-6, 7):
            ax.axvline(c, color='0.6', lw=0.4)
        ax.set_xlim(-6, 6)
        ax.set_xlabel(r'grid charge $n_{\rm grid}$ conjugate to $\varphi_2$ (Cooper pairs)')
        ax.set_ylabel('probability density (1/Cooper pair)')
        ax.set_title('%s: charge density, summed over phi1\n'
                     '(weight on even n = %.3f, odd n = %.3f)'
                     % (LABELS[k], st['charge_weight_even'], st['charge_weight_odd']),
                     fontsize=10)
    fig.suptitle('Four-mode Gridium4Mode, %s  (f01 = %.3f MHz, |<0|grid_phi|1>| = %.3f rad)\n'
                 'cutoffs %s' % (res['label'], res['f01_MHz'], res['abs_G01'],
                                 res['cutoffs']), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------- main

FINE = dict(n1max=4, N2=61, L2=20.0, N3=121, L3=24.0, N4=6, nkeep=120)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', nargs='+', default=['ideal', 'active_default'],
                    choices=['ideal', 'active_track', 'active_default', 'active_fine',
                             's23_default'])
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    if 'ideal' in args.cases:
        res = ideal_states('d')
        s = plot_ideal(res, OUT / 'LR_states_ideal_regime_d.png')
        summary['ideal_d'] = dict(phi_expect=res['phi_expect'], **{
            k: dict(even=v['charge_weight_even'], odd=v['charge_weight_odd'],
                    tooth_sigma=v['phase_widths'].get('tooth_sigma_mean'),
                    n_teeth=v['phase_widths'].get('n_teeth'),
                    spacing=v['phase_widths'].get('tooth_spacing_median'))
            for k, v in s.items()})
        print('ideal d:', json.dumps(summary['ideal_d'], indent=1, default=float), flush=True)
        print('Wrote Figures/StateTracking/LR_states_ideal_regime_d.png', flush=True)

    active, (cK, cp) = _active_physics()
    four = {
        'active_track': ('ACTIVE (tracking cutoffs)', fm.with_caps(active, cK, cp),
                         CUTOFF_SETS['track']),
        'active_default': ('ACTIVE (default cutoffs)', fm.with_caps(active, cK, cp),
                           CUTOFF_SETS['default']),
        'active_fine': ('ACTIVE (fine theta3 grid)', fm.with_caps(active, cK, cp), FINE),
        's23_default': ('S23 limit, regime d (default cutoffs)',
                        fm.with_caps(active, 0.0, CP_MIN), CUTOFF_SETS['default']),
    }
    for key in args.cases:
        if key not in four:
            continue
        label, params, cut = four[key]
        print('Solving', label, cut, flush=True)
        res = four_mode_states(label, params, cut)
        path = OUT / ('LR_states_four_mode_%s.png' % key)
        plot_four_mode(res, path)
        summary[key] = dict(
            f01_MHz=res['f01_MHz'], abs_G01=res['abs_G01'], seconds=res['seconds'],
            cutoffs=cut, **{
                k: dict(even=v['charge_weight_even'], odd=v['charge_weight_odd'],
                        phi2_expect_phi1_0=v['phi2_expect_phi1_0'],
                        tooth_sigma_phi1_0=v['phase_widths_phi1_0'].get('tooth_sigma_mean'),
                        n_teeth=v['phase_widths_phi1_0'].get('n_teeth'),
                        spacing=v['phase_widths_phi1_0'].get('tooth_spacing_median'))
                for k, v in res['states'].items()})
        print(key, json.dumps(summary[key], indent=1, default=float), flush=True)
        print('Wrote', path.relative_to(ROOT), flush=True)
    tag = '_'.join(args.cases)
    with (OUT / ('LR_states_summary_%s.json' % tag)).open('w') as fh:
        json.dump(summary, fh, indent=1, default=float)


if __name__ == '__main__':
    main()
