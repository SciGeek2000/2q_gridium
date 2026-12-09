"""Fast-flux control of the logical doublet: flux-pulse X gates and idle DD.

Exact flux dependence
---------------------
theta_ext only enters the EJ2 KITE junction term, -EJ2 cos(theta2 + theta_ext),
and phi_ext only the EJS term, cos(theta3 + phi_ext) (see
``qchard_gridium_netlist._assemble_nonlinear_sector``).  So for offsets
d = 2 pi f from the protected point, in ANY fixed basis

    H(d_theta, d_phi) = H0 + sum_b [(cos d_b - 1) Bc_b + sin d_b Bs_b]

exactly.  Bc_b, Bs_b are fitted (least squares) from the k320 bias points
(``asym_scan --scan bias``) written in the gauge-fixed symmetric parity basis
(``bias_parity``), and the fit is checked against the combined points.

Flux-pulse X gate (``pulse``)
-----------------------------
In the parity basis a theta_ext offset is, to leading order, V sigma_x with
V ~ 2 MHz per 1e-3 period, i.e. along the three-tone gate's own X axis.
A flat-top erf pulse f(t) is propagated in the full 56-level model; the gate
is scored in the interaction picture of H0 (the tracked idle frame) against
X, with leakage.  The flat-top width is calibrated to a pi rotation.

Effective idle model (``heff``) and DD (``dd``)
-----------------------------------------------
The low doublet's effective 2x2 Hamiltonian h_b(d) (polar projection of the
two lowest eigenvectors onto the parity states) is tabulated per loop and
fitted with a polynomial; h(d_theta, d_phi) = h0 + sum_b (h_b(d_b) - h0).
1/f flux noise (S(f) = A^2 / f per loop, independent) drives the idle qubit;
sequences use ideal instantaneous pi pulses (their own error is reported
separately from ``pulse`` and from the three-tone gate).

    python -m Simulations.ThreeToneGate.flux_control fit
    python -m Simulations.ThreeToneGate.flux_control pulse
    python -m Simulations.ThreeToneGate.flux_control dd
    python -m Simulations.ThreeToneGate.flux_control plot
"""

from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erf

from Simulations.ThreeToneGate import asym_scan, bias_parity
from Simulations.ThreeToneGate.pulses import TWO_PI, all_metrics

OUT = asym_scan.ROOT / 'Figures' / 'ThreeToneGate' / 'flux'
NLEV = 56
RUNG = 'k320'
#bias -> (points of asym_scan.BIAS_POINTS, index into the (dng, dphi, dtheta) tuple)
LOOPS = {'theta': ((9, 10, 11, 12), 2), 'phi': ((5, 6, 7, 8), 1)}


# ------------------------------------------------------------------ model

def _h_sym(idx):
    """Biased Hamiltonian (absolute energies) in the gauged sym basis, NLEV."""
    d = asym_scan.load(RUNG, idx, 'bias')
    S, E = d['S'], d['E']
    H = (S * E[None, :]) @ S.conj().T
    H = 0.5 * (H + H.conj().T)[:NLEV, :NLEV]
    ph = bias_parity.ref_phases(RUNG)[:NLEV]
    return ph.conj()[:, None] * H * ph[None, :]


@lru_cache(None)
def model():
    H0 = _h_sym(0)
    out = dict(H0=H0)
    for b, (idxs, k) in LOOPS.items():
        dl = np.array([TWO_PI * asym_scan.BIAS_POINTS[i][k] for i in idxs])
        A = np.stack([np.cos(dl) - 1, np.sin(dl)], 1)                 #(npts, 2)
        Y = np.stack([_h_sym(i) - H0 for i in idxs])                  #(npts, n, n)
        coef, *_ = np.linalg.lstsq(A, Y.reshape(len(idxs), -1), rcond=None)
        Bc, Bs = (c.reshape(NLEV, NLEV) for c in coef)
        out[b] = (0.5 * (Bc + Bc.conj().T), 0.5 * (Bs + Bs.conj().T))
        res = Y - np.einsum('pk,kij->pij', A, np.stack([Bc, Bs]))
        out[b + '_resid'] = [float(np.abs(r[:12, :12]).max()) for r in res]
        out[b + '_scale'] = [float(np.abs(y[:12, :12]).max()) for y in Y]
    return out


def hamiltonian(d_theta=0.0, d_phi=0.0, m=None):
    m = model() if m is None else m
    H = m['H0'].copy()
    for b, d in (('theta', d_theta), ('phi', d_phi)):
        if d:
            Bc, Bs = m[b]
            H = H + (np.cos(d) - 1) * Bc + np.sin(d) * Bs
    return H


def check_fit():
    m = model()
    rep = {}
    for b in LOOPS:
        rep[b] = dict(resid_GHz=m[b + '_resid'], scale_GHz=m[b + '_scale'],
                      V01_MHz_per_1e3_period=float(1e3 * np.real(m[b][1][0, 1]) * TWO_PI * 1e-3))
        print(b, 'fit residual (12x12 block, GHz)', np.round(m[b + '_resid'], 7),
              'of', np.round(m[b + '_scale'], 4))
    #additivity check on the combined points (they also contain ng = f; ng is
    #negligible: |V01| 1.1 kHz at 1e-2)
    for i in (13, 14):
        p = asym_scan.BIAS_POINTS[i]
        Hp = hamiltonian(TWO_PI * p[2], TWO_PI * p[1])
        Hx = _h_sym(i)
        e_p = np.linalg.eigvalsh(Hp)[:12]
        e_x = np.linalg.eigvalsh(Hx)[:12]
        rep['p%02d' % i] = dict(max_level_err_MHz=float(1e3 * np.abs((e_p - e_p[0]) - (e_x - e_x[0])).max()),
                                f01_pred_MHz=float(1e3 * (e_p[1] - e_p[0])),
                                f01_exact_MHz=float(1e3 * (e_x[1] - e_x[0])),
                                V01_pred_kHz=float(1e6 * abs(Hp[0, 1])),
                                V01_exact_kHz=float(1e6 * abs(Hx[0, 1])))
        print('p%02d' % i, rep['p%02d' % i])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'fit_check.json').write_text(json.dumps(rep, indent=1))
    return rep


# ------------------------------------------------------- flux-pulse gate

def pulse_shape(t, amp, width, sigma):
    """Flat-top erf pulse: rise centred at 3 sigma, fall at 3 sigma + width."""
    t1 = 3 * sigma
    t2 = t1 + width
    s = np.sqrt(2) * sigma
    return 0.5 * amp * (erf((t - t1) / s) - erf((t - t2) / s))


def run_pulse(amp, width, sigma, bias='theta', dt=0.01, m=None):
    """Full-model propagation of a flux pulse; amp in periods (f)."""
    m = model() if m is None else m
    T = width + 6 * sigma
    nt = max(int(np.ceil(T / dt)), 1)
    dt = T / nt
    t = (np.arange(nt) + 0.5) * dt
    f = pulse_shape(t, amp, width, sigma)
    H0 = m['H0']
    Bc, Bs = m[bias]
    psi = np.zeros((NLEV, 2), complex)
    psi[0, 0] = psi[1, 1] = 1.0
    for fm in f:
        d = TWO_PI * fm
        H = H0 + (np.cos(d) - 1) * Bc + np.sin(d) * Bs
        lm, Vm = np.linalg.eigh(H)
        psi = Vm @ (np.exp(-1j * TWO_PI * lm * dt)[:, None] * (Vm.conj().T @ psi))
    #interaction picture of H0 (tracked idle frame)
    l0, V0 = np.linalg.eigh(H0)
    phi = V0 @ (np.exp(1j * TWO_PI * l0 * T)[:, None] * (V0.conj().T @ psi))
    r = all_metrics(phi)
    r.update(T=T, width=width, amp=amp, sigma=sigma)
    return r


def calibrate_pi(amp, sigma, bias='theta', m=None, dt=0.02):
    m = model() if m is None else m
    V = abs(np.real(m[bias][1][0, 1])) * np.sin(TWO_PI * amp)        #GHz, leading order
    #pi rotation: 2 pi V (area / amp) = pi / 2; the erf flat-top area is amp * width
    w0 = 1.0 / (4 * V)
    f = lambda w: 1 - run_pulse(amp, w, sigma, bias, dt, m)['F_vz']
    res = minimize_scalar(f, bracket=(0.8 * w0, w0, 1.2 * w0), tol=1e-6)
    r = run_pulse(amp, res.x, sigma, bias, dt, m)
    #amplitude sensitivity: 1 % amplitude error
    rp = run_pulse(amp * 1.01, res.x, sigma, bias, dt, m)
    r.update(F_vz_amp1pct=rp['F_vz'], V_lead_MHz=1e3 * V)
    return r


def pulse_scan():
    OUT.mkdir(parents=True, exist_ok=True)
    m = model()
    rows = []
    for amp in (1e-3, 2e-3, 3e-3, 5e-3, 1e-2):
        for sigma in (0.25, 0.5, 1.0, 2.0):
            t0 = time.time()
            r = calibrate_pi(amp, sigma, m=m)
            r = {k: float(v) for k, v in r.items() if np.isscalar(v)}
            r['bias'] = 'theta'
            rows.append(r)
            print('theta amp %.0e sigma %.2f ns: T %.2f ns  F %.6f  F_vz %.6f  leak %.1e  '
                  'F_vz(+1%% amp) %.6f  (%.0f s)'
                  % (amp, sigma, r['T'], r['F'], r['F_vz'], r['leak'], r['F_vz_amp1pct'],
                     time.time() - t0), flush=True)
    (OUT / 'flux_pulse_scan.json').write_text(json.dumps(rows, indent=1))
    return rows


# --------------------------------------------------------- effective 2x2

def h_eff(d, bias, m=None):
    """Effective doublet Hamiltonian components (h0, hx, hy, hz) in GHz."""
    H = hamiltonian(**{'d_' + bias: d}, m=m)
    E, W = np.linalg.eigh(H)
    B = W[:2, :2]                                   #<sym_s | eig_t>, s, t in {0, 1}
    u, _, vh = np.linalg.svd(B)
    U = u @ vh                                      #polar factor
    h = U @ np.diag(E[:2]) @ U.conj().T
    return np.array([0.5 * np.real(h[0, 0] + h[1, 1]), np.real(h[0, 1]),
                     -np.imag(h[0, 1]), 0.5 * np.real(h[0, 0] - h[1, 1])])


@lru_cache(None)
def heff_poly(bias, dmax=2e-3, deg=4, npts=41):
    m = model()
    ds = np.linspace(-dmax, dmax, npts)
    hs = np.array([h_eff(d, bias, m) for d in ds])
    coef = [np.polyfit(ds, hs[:, c], deg) for c in range(4)]
    err = max(float(np.abs(np.polyval(coef[c], ds) - hs[:, c]).max()) for c in range(4))
    return coef, err


# ------------------------------------------------------------ noise + DD

def one_over_f(A, n, dt, nreal, rng, f_low=1e-2):
    """Real 1/f noise traces (n, nreal): single-sided S(f) = A^2 / f for f in
    [f_low, 1/(2 dt)].  Components below 1/(n dt) are a static Gaussian."""
    df = 1.0 / (n * dt)
    k = np.arange(1, n // 2 + 1)
    S = A ** 2 / (k * df)
    a = rng.standard_normal((len(k), nreal))
    b = rng.standard_normal((len(k), nreal))
    Z = np.zeros((n // 2 + 1, nreal), complex)
    Z[1:] = (n / 2) * np.sqrt(S * df)[:, None] * (a - 1j * b)
    x = np.fft.irfft(Z, n=n, axis=0)
    sig_qs = A * np.sqrt(np.log(df / f_low)) if df > f_low else 0.0
    return x + sig_qs * rng.standard_normal(nreal)[None, :]


def _qmul(a, b):
    """SU(2) product a b with U = q0 - i q.sigma, arrays (..., 4)."""
    a0, av = a[..., :1], a[..., 1:]
    b0, bv = b[..., :1], b[..., 1:]
    c0 = a0 * b0 - np.sum(av * bv, -1, keepdims=True)
    cv = a0 * bv + b0 * av + np.cross(av, bv)
    return np.concatenate([c0, cv], -1)


def _qexp(hx, hy, hz, dt):
    """exp(-i 2 pi dt h.sigma) as quaternions, vectorised."""
    n = np.sqrt(hx ** 2 + hy ** 2 + hz ** 2)
    a = TWO_PI * dt * n
    s = np.where(n > 0, np.sin(a) / np.where(n > 0, n, 1), 0.0)
    return np.stack([np.cos(a), s * hx, s * hy, s * hz], -1)


PULSE_Q = {'X': np.array([0.0, 1.0, 0.0, 0.0]), 'Y': np.array([0.0, 0.0, 1.0, 0.0])}


def sequence(kind, T, f01):
    """[(time_ns, 'X'|'Y'), ...] for a total idle time T (ns)."""
    if kind == 'free':
        return []
    if kind == 'hahn':
        return [(T / 2, 'X')]
    if kind.startswith('sync'):                     #X-CPMG, tau = n / f01
        tau = float(kind[4:]) / f01
    elif kind.startswith('cpmg'):                   #X-CPMG, tau in ns
        tau = float(kind[4:])
    elif kind.startswith('xy4_'):
        tau = float(kind[4:])
        n = int(round(T / tau))
        return [((k + 0.5) * tau, 'XY'[k % 2]) for k in range(n)]
    n = int(round(T / tau))
    return [((k + 0.5) * tau, 'X') for k in range(n)]


def cycle(kind, f01):
    """Length (ns) of one complete cycle of the sequence (T must be a multiple)."""
    if kind.startswith('sync'):
        return 2 * float(kind[4:]) / f01
    if kind.startswith('cpmg'):
        return 2 * float(kind[4:])
    if kind.startswith('xy4_'):
        return 4 * float(kind[4:])
    return None


def simulate(kind, Ts, noise, dt, static=(0.0, 0.0)):
    """Average gate fidelity of the idle sequence vs the ideal (noise-free,
    same pulses, same static offset) sequence, for each T in Ts.

    noise: dict bias -> (n, nreal) flux traces (periods); dt in ns."""
    coefs = {b: heff_poly(b)[0] for b in LOOPS}
    h0 = np.array([np.polyval(coefs['theta'][c], 0.0) for c in range(4)])
    nreal = next(iter(noise.values())).shape[1]

    def h_at(dth, dph):
        h = h0[1:, None] + 0 * dth
        for b, d in (('theta', dth), ('phi', dph)):
            h = h + np.array([np.polyval(coefs[b][c], d) - h0[c] for c in (1, 2, 3)])
        return h                                                    #(3, nreal)

    f01 = 2 * abs(h0[3])
    hs = h_at(np.full(1, TWO_PI * static[0]), np.full(1, TWO_PI * static[1]))[:, 0]
    qi = _qexp(*hs, dt)

    def run(pul, checkpoints):
        nst = max(checkpoints)
        pidx = {}
        for tp, p in pul:
            pidx.setdefault(min(int(round(tp / dt)), nst), []).append(p)
        U = np.zeros((nreal, 4))
        U[:, 0] = 1
        Ui = np.array([1.0, 0, 0, 0])
        res, npul = {}, 0
        for s in range(nst + 1):
            for p in pidx.get(s, ()):
                U = _qmul(PULSE_Q[p][None, :], U)
                Ui = _qmul(PULSE_Q[p], Ui)
                npul += 1
            if s in checkpoints:
                ov = U @ Ui                             #Tr(Ui^+ U)/2 = Ui0 U0 + Ui.U
                F = (4 * ov ** 2 + 2) / 6
                res[s] = dict(T=s * dt, F=float(F.mean()),
                              F_std=float(F.std() / np.sqrt(nreal)), npulses=npul)
            if s == nst:
                break
            h = h_at(TWO_PI * (static[0] + noise['theta'][s]),
                     TWO_PI * (static[1] + noise['phi'][s]))
            U = _qmul(_qexp(h[0], h[1], h[2], dt), U)
            Ui = _qmul(qi, Ui)
        return [res[c] for c in sorted(res)]

    steps = sorted({int(round(T / dt)) for T in Ts})
    if kind == 'hahn':                                  #pulse position depends on T
        return [run(sequence(kind, s * dt, f01), {s})[0] for s in steps]
    #periodic (or free): one pass, checkpoints at the requested (cycle-aligned) T
    return run(sequence(kind, max(steps) * dt, f01), set(steps))


#pulses are pi rotations about the LAB parity-basis X (= a theta_ext flux
#pulse) or Y (three-tone gate with shifted loop phase).  The flux noise is
#V(t) sigma_x in this (static-noise) frame, so X pulses COMMUTE with it: X-only
#trains ('syncN' with tau = N / f01, 'cpmgT' with tau = T ns) cannot decouple
#it, and for tau << 1/f01 they average away the f01 sigma_z term that
#otherwise suppresses V to second order.  XY-4 needs a Y (or Z) pulse.
SCHEMES = ('free', 'hahn', 'sync1', 'sync0.5', 'sync0.25', 'sync0.125',
           'cpmg250', 'xy4_2000', 'xy4_1000', 'xy4_500', 'xy4_250')


def t1_golden_rule(A, bias='theta'):
    """Parity-flip time from 1/f flux noise at f01 (single-sided S = A^2/f):
    H = (f01/2) sz + g x sx, Gamma_up + Gamma_down = (2 pi g)^2 S(f01)."""
    coef, _ = heff_poly(bias)
    g = abs(np.polyval(np.polyder(coef[1]), 0.0)) * TWO_PI * 1e9        #Hz per period
    f01 = 2 * abs(np.polyval(coef[3], 0.0)) * 1e9
    return 1.0 / ((TWO_PI * g) ** 2 * A ** 2 / f01)


def dd_scan(As=(1e-6, 2.5e-6, 5e-6), nreal=200, dt=10.0, Tmax=3e5, seed=1,
            statics=((0.0, 0.0), (1e-5, 0.0), (3e-5, 0.0))):
    OUT.mkdir(parents=True, exist_ok=True)
    coef, err = heff_poly('theta')
    coefp, errp = heff_poly('phi')
    f01 = 2 * abs(np.polyval(coef[3], 0.0))
    print('h_eff poly max err (GHz): theta %.1e  phi %.1e;  f01 %.4f MHz' % (err, errp, 1e3 * f01))
    for b, c in (('theta', coef), ('phi', coefp)):
        print(b, 'dh/dd at 0 (MHz/rad): hx %.3f hy %.3f hz %.3f' %
              tuple(1e3 * np.polyval(np.polyder(c[k]), 0.0) for k in (1, 2, 3)))
    n = int(Tmax / dt)
    rows = []
    for A in As:
        print('A %.1e: golden-rule T1 (theta noise at f01) %.0f us'
              % (A, 1e6 * t1_golden_rule(A)), flush=True)
        rng = np.random.default_rng(seed)
        noise = {b: one_over_f(A, n, dt * 1e-9, nreal, rng) for b in LOOPS}
        for st in statics:
            for kind in SCHEMES:
                cyc = cycle(kind, f01)
                Ts = np.geomspace(1e3, Tmax * 0.99, 14)
                if cyc:
                    Ts = np.unique(np.maximum(1, np.round(Ts / cyc)) * cyc)
                    Ts = Ts[Ts <= Tmax * 0.999]
                t0 = time.time()
                res = simulate(kind, Ts, noise, dt, static=st)
                for r in res:
                    r.update(A=A, static=list(st), scheme=kind)
                rows += res
                print('A %.1e static %s %-9s ' % (A, st, kind)
                      + ' '.join('%.0fus:%.5f' % (r['T'] * 1e-3, r['F']) for r in res[::3])
                      + '  (%.0f s)' % (time.time() - t0), flush=True)
        (OUT / 'dd_scan.json').write_text(json.dumps(rows, indent=1))
    return rows


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pulses = json.loads((OUT / 'flux_pulse_scan.json').read_text())
    dd = json.loads((OUT / 'dd_scan.json').read_text())
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    #(a) flux-pulse gate
    a = ax[0]
    sig = sorted({r['sigma'] for r in pulses})
    for s in sig:
        rr = sorted([r for r in pulses if r['sigma'] == s], key=lambda r: r['amp'])
        a.semilogy([r['T'] for r in rr], [1 - r['F_vz'] for r in rr], 'o-',
                   label='1-F_vz, sigma %.2g ns' % s)
    rr = sorted([r for r in pulses if r['sigma'] == sig[0]], key=lambda r: r['amp'])
    a.semilogy([r['T'] for r in rr], [1 - r['F_vz_amp1pct'] for r in rr], 'k--',
               label='1-F_vz, +1% amplitude')
    a.semilogy([r['T'] for r in rr], [max(r['leak'], 1e-12) for r in rr], 'k:', label='leakage')
    for r in rr:
        a.annotate('%.0e' % r['amp'], (r['T'], 1 - r['F_vz']), fontsize=7,
                   textcoords='offset points', xytext=(3, 3))
    a.set_xlabel('gate time (ns)')
    a.set_title('theta_ext flux-pulse X (56 levels, k320)')
    a.legend(fontsize=7)
    #(b, c) DD
    styles = {'free': 'k-', 'hahn': 'k--', 'sync1': 'C3:', 'cpmg250': 'C3-.',
              'xy4_1000': 'C0--', 'xy4_500': 'C1-', 'xy4_250': 'C2-'}
    for a, A in zip(ax[1:], (1e-6, 5e-6)):
        for k, st in styles.items():
            rr = [r for r in dd if r['scheme'] == k and r['A'] == A and r['static'] == [0.0, 0.0]]
            if rr:
                a.semilogx([r['T'] * 1e-3 for r in rr], [r['F'] for r in rr], st, label=k)
        a.set_ylim(0.5, 1.005)
        a.axhline(0.999, color='0.7', lw=0.8)
        a.set_xlabel('idle time (us)')
        a.set_ylabel('average idle gate fidelity')
        a.set_title('1/f flux noise, A = %.1f uPhi0/rtHz per loop' % (A * 1e6))
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / 'flux_control.png', dpi=150)
    print('wrote', OUT / 'flux_control.png')


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('fit', 'pulse', 'heff', 'dd', 'plot'):
        sub.add_parser(c)
    a = ap.parse_args(argv)
    if a.cmd == 'fit':
        check_fit()
    elif a.cmd == 'pulse':
        pulse_scan()
    elif a.cmd == 'heff':
        for b in LOOPS:
            c, e = heff_poly(b)
            print(b, 'max poly err %.2e GHz' % e)
            for d in (0.0, 1e-5, 1e-4, 1e-3):
                print('  d = 2pi x %.0e:' % d, np.round(1e6 * h_eff(TWO_PI * d, b), 4), 'kHz')
    elif a.cmd == 'plot':
        plot()
    else:
        dd_scan()


if __name__ == '__main__':
    main()
