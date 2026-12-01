"""Grid-state quality along a "hardness" path that continues past paper regime (d).

Quality metric (independent of which basis is called logical)
--------------------------------------------------------------
A GKP code space is fixed by its two stabilizers.  For the Gridium grid,

    S_phi = exp(2 i (phi2 - phi1))      (teeth of the phase comb, spacing pi)
    S_n   = exp(2 pi i n)               (teeth of the charge comb, spacing 1),

where exp(2 pi i n) translates phi2 by 2 pi at fixed phi1 and phi3 (paper
Eq. S26 term -ES cos 2 pi (n1 + n2)).  In the ideal model (Eq. 2) phi1 = 0.
For Gaussian teeth of density r.m.s. width sigma,
    |<S_phi>| = exp(-2 sigma_phi^2),  |<S_n>| = exp(-2 pi^2 sigma_n^2).
Rescaling to the square GKP lattice (x = phi/sqrt(pi), p = sqrt(pi) n,
[x, p] = i, stabilizers exp(2 i sqrt(pi) x), exp(2 i sqrt(pi) p)) gives
    Delta_x^2 = 2 sigma_phi^2 / pi ,  Delta_p^2 = 2 pi sigma_n^2 ,
and squeezing S = -10 log10(Delta^2) in dB (vacuum: 0 dB).
Values are traces over the code space (lowest doublet) divided by 2, so they
do not depend on the basis chosen inside the doublet.

Four-mode coordinates (qchard_gridium_netlist):
    phi1 = theta1 + theta2 + theta3, phi2 = theta3 + theta2/2, phi3 = theta2/2
    phi2 - phi1 = -(theta1 + theta2/2)
    S_phi = exp(-2 i theta1) exp(-i theta2)   (theta1 in the charge basis)
    S_n   : theta3 -> theta3 + 2 pi (theta1 -> theta1 - 2 pi is the identity on
            the compact charge basis at ng = 0).

Hardness path
-------------
Paper regimes a -> d raise EJ and lower EL = ELK, with EJS, ECS (and hence ES)
fixed.  ``PATH`` continues this past (d).  Two capacitive variants:
'device' (eps_K = 2.5, eps_p = 5.5, paper Table S2) and 's23' (cK = 0,
cp = 1e-3, the Born-Oppenheimer S23 limit of node 4).

Mapping to Eq. 2: no closed form exists in the SI.  The ideal tier uses an
extrapolation anchored on Table S1 (d): E2J proportional to EJ, EL(Eq. 2)
proportional to EL' = 2 ELK EL / (2 ELK + EL), EC and ES fixed.  The
four-mode tier tests this: effective (E2J/EC, ES/EL) are recovered from the
measured sigma_phi, sigma_n by inverting the ideal map.

Run (repo root):
    python -m Simulations.StateTracking.grid_quality ideal
    python -m Simulations.StateTracking.grid_quality fourmode --point 2 --variant s23
    python -m Simulations.StateTracking.grid_quality collect
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from Simulations.Rabi_3Photon import gridium_params as gp
from Simulations.StateTracking import ideal_effective as ie

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Figures' / 'StateTracking' / 'grid_quality'

#paper Table S1 regime (d) Eq. 2 fit: the anchor for the extrapolated mapping
ANCHOR_EQ2 = dict(ie.TABLE_S1_EQ2['d'])
ANCHOR_CIRCUIT = dict(gp.REGIME_D)

#hardness path A: index 0 = regime (d); EJS, ECS, EC fixed
PATH = [
    dict(EJ=10.0, EL=0.20),
    dict(EJ=14.0, EL=0.14),
    dict(EJ=20.0, EL=0.10),
    dict(EJ=28.0, EL=0.07),
    dict(EJ=40.0, EL=0.05),
    dict(EJ=56.0, EL=0.035),
]

#hardness path B: as A, but the QPS junction is hardened with EJ
#(EJS = 4 EJ/10, ECS fixed).  The term -EJS cos(theta1+theta2+theta3)
#localises phi1 more strongly as EJS/ECS grows, at the price of a smaller
#phase-slip amplitude ES.  Tests whether phi1 fluctuations limit the
#four-mode phase squeezing dB_x on path A.
PATH_B = [dict(p, EJS=4.0 * p['EJ'] / 10.0) for p in PATH]

PATHS = {'A': PATH, 'B': PATH_B}

VARIANTS = {
    'device': dict(cK=1.0 / 2.5, cp=1.0 / 5.5),
    's23': dict(cK=0.0, cp=1.0e-3),
}


def el_prime(EL, ELK):
    return 2 * ELK * EL / (2 * ELK + EL)


def circuit_point(k, path='A'):
    q = PATHS[path][k]
    p = dict(ANCHOR_CIRCUIT)
    p.update(EJ=q['EJ'], EL=q['EL'], ELK=q['EL'])
    if 'EJS' in q:
        p['EJS'] = q['EJS']
    return p


def eq2_from_circuit(c):
    """Anchored extrapolation of the circuit -> Eq. 2 map (see module doc)."""
    a = ANCHOR_CIRCUIT
    return dict(
        E2J=ANCHOR_EQ2['E2J'] * c['EJ'] / a['EJ'],
        ES=ANCHOR_EQ2['ES'],
        EC=ANCHOR_EQ2['EC'],
        EL=ANCHOR_EQ2['EL'] * el_prime(c['EL'], c['ELK'])
        / el_prime(a['EL'], a['ELK']))


def squeezing(sig_phi, sig_n):
    dx2 = 2 * sig_phi ** 2 / np.pi
    dp2 = 2 * np.pi * sig_n ** 2
    return dict(sigma_phi=float(sig_phi), sigma_n=float(sig_n),
                Delta_x=float(np.sqrt(dx2)), Delta_p=float(np.sqrt(dp2)),
                dB_x=float(-10 * np.log10(dx2)), dB_p=float(-10 * np.log10(dp2)))


def sigmas_from_stabilizers(Sphi, Sn):
    Sphi = min(max(abs(Sphi), 1e-300), 1.0)
    Sn = min(max(abs(Sn), 1e-300), 1.0)
    return np.sqrt(-np.log(Sphi) / 2), np.sqrt(-np.log(Sn) / (2 * np.pi ** 2))


# ------------------------------------------------------------- ideal model

def ideal_quality(E2J, ES, EC, EL, M=192, nlev=4):
    env = (np.pi ** 2 * ES / (2 * EL)) ** 0.25
    umax = max(40.0, 10.0 * env)
    E, V, x = ie.grid_eigensystem(E2J, ES, EC, EL, nlev=nlev, M=M, umax=umax)
    C = V[:, :2]
    Sphi = C.T @ (np.cos(2 * x)[:, None] * C)
    shifted = np.zeros_like(C)
    shifted[:-M] = C[M:]                     #psi(phi + 2 pi)
    Sn = C.T @ shifted
    Sn = 0.5 * (Sn + Sn.T)
    phi01 = C.T @ (x[:, None] * C)
    sphi = float(np.trace(Sphi) / 2)
    sn = float(np.trace(Sn) / 2)
    sig = sigmas_from_stabilizers(sphi, sn)
    out = dict(params=dict(E2J=E2J, ES=ES, EC=EC, EL=EL),
               S_phi=sphi, S_n=sn,
               f01_MHz=float((E[1] - E[0]) * 1e3),
               f02_MHz=float((E[2] - E[0]) * 1e3),
               abs_phi01=float(abs(np.linalg.eigvalsh(phi01)).max()),
               predicted=dict(tooth_sigma=(EC / (8 * E2J)) ** 0.25,
                              envelope_sigma=env))
    out.update(squeezing(*sig))
    return out


def ideal_map(E2J_vals, EL_vals, ES=None, EC=None):
    ES = ANCHOR_EQ2['ES'] if ES is None else ES
    EC = ANCHOR_EQ2['EC'] if EC is None else EC
    dBx = np.zeros((len(EL_vals), len(E2J_vals)))
    dBp = np.zeros_like(dBx)
    f01 = np.zeros_like(dBx)
    for i, EL in enumerate(EL_vals):
        for j, E2J in enumerate(E2J_vals):
            q = ideal_quality(E2J, ES, EC, EL, M=128)
            dBx[i, j], dBp[i, j], f01[i, j] = q['dB_x'], q['dB_p'], q['f01_MHz']
    return dict(E2J=list(map(float, E2J_vals)), EL=list(map(float, EL_vals)),
                ES=ES, EC=EC, dB_x=dBx.tolist(), dB_p=dBp.tolist(),
                f01_MHz=f01.tolist())


def run_ideal(path=None):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(len(PATH)):
        c = circuit_point(k)
        p = eq2_from_circuit(c)
        q = ideal_quality(**p)
        q.update(point=k, circuit=c)
        rows.append(q)
        print('point %d EJ=%5.1f EL=%5.3f | E2J=%6.2f EL2=%6.4f | '
              'dB_x=%5.1f dB_p=%5.1f f01=%.3g MHz f02=%.0f MHz'
              % (k, c['EJ'], c['EL'], p['E2J'], p['EL'], q['dB_x'], q['dB_p'],
                 q['f01_MHz'], q['f02_MHz']), flush=True)
    #paper Table S1 regimes, for reference
    table = {}
    for r, pp in ie.TABLE_S1_EQ2.items():
        table[r] = ideal_quality(**pp)
        print('Table S1 (%s): dB_x=%5.1f dB_p=%5.1f' % (
            r, table[r]['dB_x'], table[r]['dB_p']), flush=True)
    t = time.time()
    m = ideal_map(np.geomspace(3, 120, 14), np.geomspace(0.004, 0.4, 14))
    print('map: %.0f s' % (time.time() - t), flush=True)
    res = dict(anchor_eq2=ANCHOR_EQ2, anchor_circuit=ANCHOR_CIRCUIT,
               path=rows, table_s1=table, map=m)
    path = OUT / 'ideal_path.json' if path is None else Path(path)
    path.write_text(json.dumps(res, indent=1))
    print('wrote', path)
    return res


# --------------------------------------------------------- four-mode model

def n1_charge_spread(c, cK=0.0, cp=1e-3):
    """Harmonic estimate of the theta1 charge spread sigma_n1.

    theta1 is pinned by EJ1 + EJ2 + EJS (upper bound on the curvature), so
    sigma_n1 = (Eeff / (32 ECm00))^(1/4).
    """
    from Circuit_Objs.qchard_gridium_netlist import _coeffs
    eC = np.inf if cK == 0 else 1.0 / cK
    ECm = _coeffs(c['EJ'], c['EC'], c['EL'], c['ELK'], c['EJS'], c['ECS'],
                  0.0, 0.0, eC, 1.0 / cp)[0]
    return float(((2 * c['EJ'] + c['EJS']) / (32 * ECm[0, 0])) ** 0.25)


def scaled_cutoffs(c, quality='default', n1max='auto'):
    """Cutoffs scaled from ACTIVE_CUTOFFS (tuned at regime d).

    Window L grows like the envelope (EL^-1/4); points per window grow so the
    grid spacing tracks the narrowest tooth: (EC/EJ)^1/4 or, for hardened QPS
    junctions, (ECS/EJS)^1/4.  n1max='auto' keeps >= 4 sigma_n1 of theta1
    charge (base value 4 is the minimum); an int overrides.
    """
    base = gp.cutoffs(quality if quality in ('fast', 'check') else 'default')
    a = ANCHOR_CIRCUIT
    sL3 = (el_prime(a['EL'], a['ELK']) / el_prime(c['EL'], c['ELK'])) ** 0.25
    sL2 = (a['ELK'] / c['ELK']) ** 0.25
    sh = max(c['EJ'] / a['EJ'], c['EJS'] / a['EJS']) ** 0.25
    out = dict(base)
    out['L3'] = round(base['L3'] * sL3, 1)
    out['L2'] = round(base['L2'] * sL2, 1)
    for N, s in (('N3', sL3 * sh), ('N2', sL2 * sh)):
        n = int(np.ceil((base[N] - 1) * s)) + 1
        out[N] = n + (1 - n % 2)               #odd
    if n1max == 'auto':
        out['n1max'] = max(base['n1max'], int(np.ceil(4 * n1_charge_spread(c))))
    elif n1max is not None:
        out['n1max'] = int(n1max)
    return out


def four_mode_stabilizers(point, states=(0, 1)):
    """Blocks of S_phi and S_n over ``states`` for a solved FourModePoint."""
    A = point.amplitudes(list(states))        #(N3, N2, N1, N4, ns)
    x2, x3 = point.x2, point.x3
    #S_phi = exp(-2 i theta1) exp(-i theta2); exp(-2 i theta1)|n> = |n - 2>
    B = A * np.exp(-1j * x2)[None, :, None, None, None]
    Sphi = np.einsum('abnms,abnmt->st', A[:, :, :-2].conj(), B[:, :, 2:])
    #S_n: psi(theta3 + 2 pi)
    A = np.ascontiguousarray(A)
    sh = np.zeros_like(A)
    t3 = x3 + 2 * np.pi
    inside = t3 <= x3[-1]
    flat = A.reshape(len(x3), -1)
    sr = CubicSpline(x3, flat.real, axis=0)
    si = CubicSpline(x3, flat.imag, axis=0)
    sh.reshape(len(x3), -1)[inside] = sr(t3[inside]) + 1j * si(t3[inside])
    Sn = np.einsum('abnms,abnmt->st', A.conj(), sh)
    norm = np.einsum('abnms,abnmt->st', A.conj(), A)
    return Sphi, Sn, norm


def state_diagnostics(pt, nshow=8):
    """Per-state characterisation used to identify non-doublet modes.

    For each final state s:
      parity          <P>
      S_phi, S_n      diagonal stabilizer expectations (|.|); grid-like code
                      states have both close to the doublet values
      theta4_n        <a^+ a> of the theta4 oscillator (Fock index)
      stage1_weights  weight on each Stage-1 (theta1,2,3) eigenstate (top 3)
      n1_rms, theta2_rms, theta3_rms, phi1_rms
                      r.m.s. charge of theta1 and phase widths of theta2,
                      theta3 and phi1 = theta1+theta2+theta3 (circular for
                      theta1: phi1_rms uses <cos phi1>)
    Stage-1 levels w1 and the bare theta4 quantum ho4 are stored alongside,
    so E_s ~ w1[a] - w1[0] + m * ho4 identifies the excitation.
    """
    ns = min(nshow, pt.nlev)
    W3 = pt.W3()[:, :, :ns]                               #(k, N4, ns)
    pa = np.einsum('ams,ams->as', W3.conj(), W3).real      #Stage-1 weights
    pm = np.einsum('ams,ams->ms', W3.conj(), W3).real      #theta4 Fock weights
    A = pt.amplitudes(np.arange(ns))                       #(N3, N2, N1, N4, ns)
    dens = np.einsum('abnms,abnms->abns', A.conj(), A).real  #(N3, N2, N1, ns)
    nvec = np.arange(-(pt.N1 // 2), pt.N1 // 2 + 1)
    x2, x3 = pt.x2, pt.x3
    #<cos(theta1 + theta2 + theta3)>: cos theta1 shifts n1 by +-1
    Ared = A
    e23 = np.exp(1j * (x3[:, None] + x2[None, :]))[:, :, None, None, None]
    #<e^{i theta1}>: e^{i theta1}|n> = |n+1>
    shift = np.einsum('abnms,abnms->s', Ared[:, :, 1:].conj(),
                      (e23 * Ared)[:, :, :-1])
    cos_phi1 = shift.real
    Sphi, Sn, _ = four_mode_stabilizers(pt, range(ns))
    rows = []
    for s in range(ns):
        order = np.argsort(pa[:, s])[::-1][:3]
        rows.append(dict(
            state=s,
            parity=float(pt.parity[s]),
            S_phi=float(abs(Sphi[s, s])), S_n=float(abs(Sn[s, s])),
            theta4_n=float(np.dot(np.arange(pt.N4), pm[:, s])),
            stage1_weights=[[int(a), float(pa[a, s])] for a in order],
            n1_rms=float(np.sqrt(np.einsum('abns,n->', dens[..., s:s + 1],
                                           nvec ** 2))),
            theta2_rms=float(np.sqrt(np.einsum('abns,b->', dens[..., s:s + 1],
                                               x2 ** 2))),
            theta3_rms=float(np.sqrt(np.einsum('abns,a->', dens[..., s:s + 1],
                                               x3 ** 2))),
            cos_phi1=float(cos_phi1[s]),
            phi1_rms=float(np.sqrt(max(-2 * np.log(max(abs(cos_phi1[s]),
                                                       1e-300)), 0.0)))))
    return rows


def out_name(k, variant, quality, path='A', tag='v2'):
    pre = 'fourmode' if path == 'A' else 'fourmode%s' % path
    suf = '' if not tag else '_' + tag
    return '%s_p%d_%s_%s%s.json' % (pre, k, variant, quality, suf)


def run_four_mode(k, variant, quality='default', density=False, out=None,
                  path='A', parity_sectors=True, n1max='auto', nlev=8):
    from Simulations.StateTracking import four_mode_states as fm
    c = circuit_point(k, path)
    v = VARIANTS[variant]
    phys = fm.with_caps(dict(c, **gp.SYMMETRIC, **gp.PROTECTED_BIAS),
                        v['cK'], v['cp'])
    cut = scaled_cutoffs(c, quality, n1max)
    print('path %s point %d %s: %s\ncutoffs %s parity_sectors=%s'
          % (path, k, variant, c, cut, parity_sectors), flush=True)
    t = time.time()
    pt = fm.solve_point(phys, cut, nlev=nlev,
                        stage1_parity_sectors=parity_sectors)
    solve_s = time.time() - t
    E = pt.energies
    Sphi, Sn, norm = four_mode_stabilizers(pt)
    sphi = float(abs(np.trace(Sphi)) / 2)
    sn = float(abs(np.trace(Sn)) / 2)
    info = pt.cut_info or {}
    res = dict(point=k, path=path, variant=variant, circuit=c, caps=v,
               cutoffs=cut, quality=quality, solve_seconds=solve_s,
               solver=dict(stage1_parity_sectors=bool(parity_sectors),
                           max_PHP_minus_H=info.get('max_PHP_minus_H'),
                           n_even=info.get('n_even'), n_odd=info.get('n_odd')),
               sigma_n1_estimate=n1_charge_spread(c, v['cK'], v['cp']),
               levels_MHz=((E - E[0]) * 1e3).round(4).tolist(),
               parity=pt.parity.round(4).tolist(),
               abs_grid_phi01=float(abs(pt.grid_phi[0, 1])),
               S_phi=sphi, S_n=sn,
               S_phi_block=np.abs(Sphi).round(5).tolist(),
               S_n_block=np.abs(Sn).round(5).tolist(),
               norm_block=np.abs(norm).round(6).tolist(),
               stage1_levels_MHz=((pt.w1[:16] - pt.w1[0]) * 1e3).round(3).tolist(),
               stage1_parity=(info.get('stage1_parity') or [])[:16],
               ho4_MHz=pt.ho4_GHz * 1e3,
               states=state_diagnostics(pt, nlev),
               eq2_extrapolated=eq2_from_circuit(c))
    res.update(squeezing(*sigmas_from_stabilizers(sphi, sn)))
    if density:
        from Simulations.StateTracking.logical_basis_check import four_mode_case
        d, _ = four_mode_case('p%d_%s' % (k, variant), phys, cut, nlev=6)
        res['density'] = {key: d[key] for key in (
            'B_LR_fixed_phi1_weighted', 'B_LR_traced',
            'tooth_sigma_0_weighted', 'envelope_sigma_0_weighted') if key in d}
    print('levels MHz', res['levels_MHz'])
    print('parity', res['parity'])
    print('S_phi=%.4f S_n=%.4f -> dB_x=%.1f dB_p=%.1f |G01|=%.3f (%.0f s)'
          % (sphi, sn, res['dB_x'], res['dB_p'], res['abs_grid_phi01'], solve_s),
          flush=True)
    for r in res['states']:
        print('  s%d P=%+.2f Sphi=%.3f Sn=%.3f m4=%.2f n1=%.2f th2=%.2f th3=%.2f '
              'cos(phi1)=%.3f stage1=%s' % (
                  r['state'], r['parity'], r['S_phi'], r['S_n'], r['theta4_n'],
                  r['n1_rms'], r['theta2_rms'], r['theta3_rms'], r['cos_phi1'],
                  [(a, round(w, 3)) for a, w in r['stage1_weights']]))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / out_name(k, variant, quality, path) if out is None else Path(out)
    out.write_text(json.dumps(res, indent=1))
    print('wrote', out)
    return res


# -------------------------------------------------------------- collect

MODE_CLASSES = {
    'logical': ('k', 'o'),
    'theta3 envelope (phi2 envelope)': ('C0', 's'),
    'theta2 (KITE loop)': ('C2', '^'),
    'phi1 / theta1 (QPS)': ('C1', 'D'),
    'theta4 (node-4 oscillator)': ('C4', 'v'),
    'other': ('0.5', 'x'),
}

#theta4 occupation above which a spatially-labelled mode is called hybridised
HYBRID_THETA4_N = 0.3


def classify_states(states):
    """Label each state by which coordinate carries the excitation.

    Ratios against the ground state, checked in this order: theta2 r.m.s.
    width up by > 25 % (KITE loop); theta3 r.m.s. width up by > 25 %
    (envelope); theta4 Fock occupation > 0.5 with no width change (bare
    node-4 oscillator); |<cos phi1>| changed by > 0.1 or n1 r.m.s. up by
    > 15 % (QPS / theta1).  States 0, 1 are the code doublet.  Hybridisation
    with theta4 is reported separately (``theta4_n``, HYBRID_THETA4_N).
    """
    g = states[0]
    out = []
    for r in states:
        if r['state'] < 2:
            lab = 'logical'
        elif r['theta2_rms'] > 1.25 * g['theta2_rms']:
            lab = 'theta2 (KITE loop)'
        elif r['theta3_rms'] > 1.25 * g['theta3_rms']:
            lab = 'theta3 envelope (phi2 envelope)'
        elif r['theta4_n'] > 0.5:
            lab = 'theta4 (node-4 oscillator)'
        elif (abs(abs(r['cos_phi1']) - abs(g['cos_phi1'])) > 0.1
              or r['n1_rms'] > 1.15 * g['n1_rms']):
            lab = 'phi1 / theta1 (QPS)'
        else:
            lab = 'other'
        out.append(lab)
    return out


def _load_runs():
    rows = []
    for p in sorted(OUT.glob('fourmode*_p*.json')):
        if p.name.endswith('_fast.json'):
            continue                        #superseded exploration runs
        q = json.loads(p.read_text())
        q['file'] = p.name
        q.setdefault('path', 'A')
        q['version'] = 'v2' if 'solver' in q else 'v1'
        rows.append(q)
    return rows


def _series(runs, var, quality, path='A', version='v2'):
    return sorted([q for q in runs if q['variant'] == var
                   and q.get('quality', 'fast') == quality and q['path'] == path
                   and q['version'] == version], key=lambda q: q['point'])


def collect():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ideal = json.loads((OUT / 'ideal_path.json').read_text())
    four = _load_runs()
    plot_path_b(four, ideal, plt)
    plot_modes(four, plt)
    plot_attribution(four, plt)
    write_table(four)
    m = ideal['map']
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))

    E2J, EL = np.array(m['E2J']), np.array(m['EL'])
    dmin = np.minimum(np.array(m['dB_x']), np.array(m['dB_p']))
    cs = ax[0].contourf(E2J / m['EC'], m['ES'] / EL, dmin, levels=np.arange(0, 26, 2),
                        cmap='viridis')
    ax[0].contour(E2J / m['EC'], m['ES'] / EL, dmin, levels=[10, 15, 20],
                  colors='w', linewidths=0.8)
    fig.colorbar(cs, ax=ax[0], label='min(dB_x, dB_p) [dB]')
    for r, q in ideal['table_s1'].items():
        p = q['params']
        ax[0].plot(p['E2J'] / p['EC'], p['ES'] / p['EL'], 'rs')
        ax[0].annotate(r, (p['E2J'] / p['EC'], p['ES'] / p['EL']), color='r',
                       xytext=(4, 4), textcoords='offset points')
    pe = np.array([[q['params']['E2J'] / q['params']['EC'],
                    q['params']['ES'] / q['params']['EL']] for q in ideal['path']])
    ax[0].plot(pe[:, 0], pe[:, 1], 'w.-', label='hardness path (extrapolated Eq. 2)')
    ax[0].set_xscale('log'); ax[0].set_yscale('log')
    ax[0].set_xlabel('E2J / EC'); ax[0].set_ylabel('ES / EL (Eq. 2)')
    ax[0].set_title('Ideal Eq. 2 grid quality (ES=%.2f, EC=%.2f GHz)' % (m['ES'], m['EC']))
    ax[0].legend(loc='lower right', fontsize=8)

    ks = [q['point'] for q in ideal['path']]
    ax[1].plot(ks, [q['dB_x'] for q in ideal['path']], 'k-o', label='ideal (extrap.) dB_x')
    ax[1].plot(ks, [q['dB_p'] for q in ideal['path']], 'k--s', label='ideal (extrap.) dB_p')
    styles = {'s23': 'C0', 'device': 'C3'}

    def series(var, quality, version='v2'):
        return _series(four, var, quality, 'A', version)

    for var, col in styles.items():
        rows = series(var, 'default')
        if rows:
            ax[1].plot([q['point'] for q in rows], [q['dB_x'] for q in rows], '-o',
                       color=col, label='4-mode %s dB_x' % var)
            ax[1].plot([q['point'] for q in rows], [q['dB_p'] for q in rows], '--s',
                       color=col, label='4-mode %s dB_p' % var)
        old = series(var, 'default', 'v1')
        if old:
            ax[1].plot([q['point'] for q in old], [q['dB_x'] for q in old], 'o',
                       mfc='none', color=col, alpha=0.5, ms=9,
                       label='%s v1 (n1max=4, plain eigsh)' % var)
            ax[1].plot([q['point'] for q in old], [q['dB_p'] for q in old], 's',
                       mfc='none', color=col, alpha=0.5, ms=9)
    ax[1].set_xticks(ks)
    ax[1].set_xticklabels(['%d\nEJ=%g\nEL=%g' % (q['point'], q['circuit']['EJ'],
                                                  q['circuit']['EL']) for q in ideal['path']],
                          fontsize=8)
    ax[1].set_xlabel('hardness point (0 = paper regime d; EL = ELK, GHz)')
    ax[1].set_ylabel('squeezing [dB]')
    ax[1].set_title('Grid quality along the hardness path')
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)

    ax[2].semilogy(ks, [max(q['f01_MHz'], 1e-12) for q in ideal['path']], 'k-o',
                   label='ideal f01')
    ax[2].semilogy(ks, [q['f02_MHz'] for q in ideal['path']], 'k--s', label='ideal f02')
    for var, col in styles.items():
        rows = series(var, 'default')
        if rows:
            ax[2].semilogy([q['point'] for q in rows],
                           [max(q['levels_MHz'][1], 1e-12) for q in rows], '-o',
                           color=col, label='4-mode %s f01' % var)
            ax[2].semilogy([q['point'] for q in rows], [q['levels_MHz'][2] for q in rows],
                           '--s', color=col, label='4-mode %s f02' % var)
    ax[2].set_xticks(ks)
    ax[2].set_xlabel('hardness point')
    ax[2].set_ylabel('frequency [MHz]')
    ax[2].set_title('Logical splitting f01 and first gap f02')
    ax[2].legend(fontsize=7)
    ax[2].grid(alpha=0.3, which='both')
    fig.tight_layout()
    path = OUT / 'grid_quality_summary.png'
    fig.savefig(path, dpi=140)
    print('wrote', path)


def plot_path_b(four, ideal, plt):
    """Path A (EJS fixed) vs path B (EJS = 0.4 EJ): squeezing and phi1 pinning."""
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ks = [q['point'] for q in ideal['path']]
    ax[0].plot(ks, [q['dB_x'] for q in ideal['path']], 'k-', lw=2, alpha=0.4,
               label='ideal Eq. 2 (extrap.)')
    ax[1].plot(ks, [q['dB_p'] for q in ideal['path']], 'k-', lw=2, alpha=0.4,
               label='ideal Eq. 2 (extrap.)')
    for var, col in (('s23', 'C0'), ('device', 'C3')):
        A = _series(four, var, 'default', 'A')
        #path B point 0 is the same circuit as path A point 0
        B = [q for q in A if q['point'] == 0] + _series(four, var, 'default', 'B')
        for rows, ls, lab in ((A, '-o', 'A: EJS=4'), (B, ':D', 'B: EJS=0.4 EJ')):
            if not rows:
                continue
            k = [q['point'] for q in rows]
            ax[0].plot(k, [q['dB_x'] for q in rows], ls, color=col,
                       label='%s %s' % (var, lab))
            ax[1].plot(k, [q['dB_p'] for q in rows], ls, color=col,
                       label='%s %s' % (var, lab))
            ax[2].plot(k, [abs(q['states'][0]['cos_phi1']) for q in rows], ls,
                       color=col, label='%s %s' % (var, lab))
    labels = ['%d\nEJ=%g' % (q['point'], q['circuit']['EJ']) for q in ideal['path']]
    for a, t, y in ((ax[0], 'Phase squeezing dB_x (S_phi)', 'dB_x [dB]'),
                    (ax[1], 'Charge squeezing dB_p (S_n)', 'dB_p [dB]'),
                    (ax[2], 'QPS phase localisation: |<cos phi1>| in |0>',
                     '|<cos(theta1+theta2+theta3)>|')):
        a.set_xticks(ks); a.set_xticklabels(labels, fontsize=8)
        a.set_title(t); a.set_ylabel(y); a.set_xlabel('hardness point')
        a.grid(alpha=0.3); a.legend(fontsize=7)
    fig.tight_layout()
    path = OUT / 'grid_quality_pathB.png'
    fig.savefig(path, dpi=140)
    print('wrote', path)


def plot_modes(four, plt):
    """Low spectrum along each path, every level labelled by classify_states."""
    groups = [(p, v) for p in ('A', 'B') for v in ('s23', 'device')
              if _series(four, v, 'default', p)]
    if not groups:
        return
    fig, ax = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 5.2),
                           squeeze=False)
    seen = set()
    for a, (p, v) in zip(ax[0], groups):
        rows = _series(four, v, 'default', p)
        if p == 'B':
            rows = [q for q in _series(four, v, 'default', 'A') if q['point'] == 0] + rows
        for q in rows:
            labs = classify_states(q['states'])
            for r, lab in zip(q['states'], labs):
                col, mk = MODE_CLASSES[lab]
                E = q['levels_MHz'][r['state']]
                x = q['point'] + 0.08 * (r['state'] % 2)
                a.plot(x, E, mk, color=col,
                       mfc=col if r['parity'] > 0 else 'none', ms=7,
                       label=None if lab in seen else lab)
                seen.add(lab)
                if r['state'] >= 2 and r['theta4_n'] > HYBRID_THETA4_N:
                    a.plot(x, E, 'o', mfc='none', mec='C4', ms=13, mew=1.2,
                           label=None if 'hyb' in seen else
                           '+ theta4 hybrid (<n4> > %.1f)' % HYBRID_THETA4_N)
                    seen.add('hyb')
            if q['ho4_MHz'] < 7000:
                a.plot(q['point'], q['ho4_MHz'], '_', color='C4', ms=14, mew=2,
                       label=None if 'ho4' in seen else 'bare theta4 quantum')
                seen.add('ho4')
        a.set_title('path %s, %s  (filled: P=+1, open: P=-1)' % (p, v), fontsize=9)
        a.set_xlabel('hardness point'); a.set_ylabel('E - E0 [MHz]')
        a.set_ylim(-200, 7000); a.grid(alpha=0.3)
    fig.legend(loc='lower center', ncol=len(MODE_CLASSES) + 2, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = OUT / 'grid_quality_modes.png'
    fig.savefig(path, dpi=140)
    print('wrote', path)


def plot_attribution(four, plt):
    """(a) p3 squeezing vs n1max and solver; (b) v1 intruders vs v2 levels."""
    conv = []
    for p in sorted((OUT / 'convergence').glob('*.json')):
        conv.append(json.loads(p.read_text()))
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for var, col in (('s23', 'C0'), ('device', 'C3')):
        pts = [(q['cutoffs']['n1max'], q) for q in conv if q['variant'] == var]
        pts += [(q['cutoffs']['n1max'], q) for q in four if q['variant'] == var
                and q['point'] == 3 and q['path'] == 'A' and q['version'] == 'v2'
                and q.get('quality') == 'default']
        pts.sort(key=lambda t: t[0])
        if pts:
            ax[0].plot([n for n, _ in pts], [q['dB_x'] for _, q in pts], '-o',
                       color=col, label='%s dB_x (parity sectors)' % var)
            ax[0].plot([n for n, _ in pts], [q['dB_p'] for _, q in pts], '--s',
                       color=col, label='%s dB_p (parity sectors)' % var)
        v1 = [q for q in four if q['variant'] == var and q['point'] == 3
              and q['version'] == 'v1' and q.get('quality') == 'default']
        for q in v1:
            ax[0].plot(4, q['dB_x'], 'x', color=col, ms=12, mew=2,
                       label='%s v1 (plain eigsh, n1max=4)' % var)
    ax[0].set_xlabel('n1max (theta1 charge cutoff)')
    ax[0].set_ylabel('squeezing [dB]')
    ax[0].set_title('Point 3 (EJ=28): dB_x is set by n1max, not the solver')
    ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)

    for a, var in zip(ax[1:], ('s23', 'device')):
        for q in _series(four, var, 'default', 'A', 'v1'):
            for E, P in zip(q['levels_MHz'][2:], q['parity'][2:]):
                a.scatter(q['point'] - 0.1, E, c=[[abs(P), 0, 1 - abs(P)]], s=30,
                          marker='x')
        for q in _series(four, var, 'default', 'A', 'v2'):
            for E, P in zip(q['levels_MHz'][2:], q['parity'][2:]):
                a.plot(q['point'] + 0.1, E, 'o', color='k',
                       mfc='k' if P > 0 else 'none', ms=6)
        a.plot([], [], 'x', color='b', label='v1 level, |P| ~ 0 (blue) .. 1 (red)')
        a.plot([], [], 'ko', mfc='none', label='v2 level (parity sectors), |P| = 1')
        a.set_title('%s: v1 sub-GHz levels have |P| ~ 0 and vanish in v2' % var,
                    fontsize=9)
        a.set_xlabel('hardness point'); a.set_ylabel('E - E0 [MHz]')
        a.legend(fontsize=7); a.grid(alpha=0.3)
    fig.tight_layout()
    path = OUT / 'grid_quality_attribution.png'
    fig.savefig(path, dpi=140)
    print('wrote', path)


def write_table(four):
    """Machine-readable summary of every v2 default run (backs the README)."""
    rows = []
    for q in sorted(four, key=lambda q: (q['path'], q['variant'], q['point'])):
        if q['version'] != 'v2' or q.get('quality') != 'default':
            continue
        labs = classify_states(q['states'])
        rows.append(dict(
            file=q['file'], path=q['path'], point=q['point'], variant=q['variant'],
            circuit=q['circuit'], cutoffs=q['cutoffs'],
            dB_x=q['dB_x'], dB_p=q['dB_p'], abs_grid_phi01=q['abs_grid_phi01'],
            f01_MHz=q['levels_MHz'][1], parity=q['parity'],
            cos_phi1_ground=q['states'][0]['cos_phi1'],
            levels=[dict(E_MHz=q['levels_MHz'][r['state']], parity=r['parity'],
                         label=lab, theta4_n=r['theta4_n'],
                         theta2_rms=r['theta2_rms'], theta3_rms=r['theta3_rms'],
                         n1_rms=r['n1_rms'], cos_phi1=r['cos_phi1'],
                         S_phi=r['S_phi'], S_n=r['S_n'])
                    for r, lab in zip(q['states'], labs)]))
    path = OUT / 'grid_quality_table.json'
    path.write_text(json.dumps(rows, indent=1))
    print('wrote', path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('ideal')
    f = sub.add_parser('fourmode')
    f.add_argument('--point', type=int, required=True)
    f.add_argument('--variant', choices=sorted(VARIANTS), default='s23')
    f.add_argument('--quality', choices=('fast', 'default', 'check'), default='default')
    f.add_argument('--density', action='store_true')
    f.add_argument('--out', default=None)
    f.add_argument('--path', choices=sorted(PATHS), default='A')
    f.add_argument('--no-parity-sectors', action='store_true',
                   help='plain Stage-1 eigsh (v1 behaviour; leaks parity)')
    f.add_argument('--n1max', default='auto')
    f.add_argument('--nlev', type=int, default=8)
    cu = sub.add_parser('cutoffs')
    cu.add_argument('--path', choices=sorted(PATHS), default='A')
    cu.add_argument('--quality', choices=('fast', 'default', 'check'), default='default')
    sub.add_parser('collect')
    a = ap.parse_args(argv)
    if a.cmd == 'ideal':
        run_ideal()
    elif a.cmd == 'fourmode':
        n1 = a.n1max if a.n1max == 'auto' else int(a.n1max)
        run_four_mode(a.point, a.variant, a.quality, a.density, a.out,
                      path=a.path, parity_sectors=not a.no_parity_sectors,
                      n1max=n1, nlev=a.nlev)
    elif a.cmd == 'cutoffs':
        for k in range(len(PATHS[a.path])):
            cp = circuit_point(k, a.path)
            c = scaled_cutoffs(cp, a.quality)
            dim = (2 * c['n1max'] + 1) * c['N2'] * c['N3']
            print(k, PATHS[a.path][k], c, 'sigma_n1 %.2f' % n1_charge_spread(cp),
                  'stage1 dim %d' % dim)
    else:
        collect()


if __name__ == '__main__':
    main()
