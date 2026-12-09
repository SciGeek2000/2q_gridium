"""Quick 2x2 estimates for dephasing-mitigation ideas (brainstorm support).

Linear idle model from ``flux_control`` (hy = 0, hz curvature negligible):

    h(t) = (f01/2) sz + [g_t d_t(t) + g_p d_p(t)] sx + drive(t)

drive(t) = (Omega/2) [-sin(w t) sx + cos(w t) sy], w = 2 pi f01: a resonant
drive that is static along Y in the frame co-rotating with the idle precession
(what the three-tone loop provides with a 90 deg loop phase).  Simulated in
the lab frame without RWA (Omega may exceed f01).

Ideas compared against the same 1/f noise realisations:
  * f01 scaling (design: larger tunnel splitting)       -> 'f01x'
  * continuous resonant Y drive (spin locking / "continuous DD") -> 'lock'
  * feed-forward of the slow noise (components below f_c
    removed, i.e. perfectly tracked between shots)        -> 'hp'
  * smaller flux noise A (loop geometry/materials)       -> A scan

    python -m Simulations.ThreeToneGate.dephasing_ideas
"""

from __future__ import annotations

import json

import numpy as np

from Simulations.ThreeToneGate import flux_control as fc
from Simulations.ThreeToneGate.pulses import TWO_PI


def params():
    ct, _ = fc.heff_poly('theta')
    cp, _ = fc.heff_poly('phi')
    gt = np.polyval(np.polyder(ct[1]), 0.0)        #GHz/rad
    gp = np.polyval(np.polyder(cp[1]), 0.0)
    f01 = 2 * abs(np.polyval(ct[3], 0.0))
    return gt, gp, f01


def noise(A, n, dt, nreal, seed=1, f_cut=None):
    rng = np.random.default_rng(seed)
    out = {}
    for b in ('theta', 'phi'):
        x = fc.one_over_f(A, n, dt * 1e-9, nreal, rng)
        if f_cut is not None:                            #ideal tracking of slow part
            X = np.fft.rfft(x, axis=0)
            f = np.fft.rfftfreq(n, dt * 1e-9)
            X[f < f_cut] = 0
            x = np.fft.irfft(X, n=n, axis=0)
        out[b] = x
    return out


def run(nz, dt, Ts, f01, gt, gp, Omega=0.0):
    nreal = nz['theta'].shape[1]
    hz = 0.5 * f01
    U = np.zeros((nreal, 4)); U[:, 0] = 1
    Ui = np.array([1.0, 0, 0, 0])
    steps = sorted({int(round(T / dt)) for T in Ts})
    res = []
    for s in range(steps[-1] + 1):
        if s in steps:
            ov = U @ Ui
            res.append(dict(T=s * dt, F=float(((4 * ov ** 2 + 2) / 6).mean())))
        if s == steps[-1]:
            break
        t = (s + 0.5) * dt
        dx = -0.5 * Omega * np.sin(TWO_PI * f01 * t)
        dy = 0.5 * Omega * np.cos(TWO_PI * f01 * t)
        hx = dx + TWO_PI * (gt * nz['theta'][s] + gp * nz['phi'][s])
        U = fc._qmul(fc._qexp(hx, np.full(nreal, dy), np.full(nreal, hz), dt), U)
        Ui = fc._qmul(fc._qexp(np.array(dx), np.array(dy), np.array(hz), dt), Ui)
    return res


def main():
    gt, gp, f01 = params()
    dt, Tmax, nreal = 10.0, 1e5, 200
    n = int(Tmax / dt)
    Ts = [2e3, 6e3, 21e3, 50e3, 99e3]
    rows = []
    print('g_theta %.1f MHz/rad, g_phi %.1f MHz/rad, f01 %.1f kHz' % (1e3 * gt, 1e3 * gp, 1e6 * f01))
    for A in (1e-6, 2.5e-6):
        nz = noise(A, n, dt, nreal)
        cases = [('baseline', dict(f01=f01))]
        cases += [('f01 x%g' % k, dict(f01=k * f01)) for k in (3, 10, 30)]
        cases += [('Y lock %.2g MHz' % (1e3 * W), dict(f01=f01, Omega=W)) for W in (0.5e-3, 1e-3, 2.5e-3, 10e-3)]
        for name, kw in cases:
            r = run(nz, dt, Ts, gt=gt, gp=gp, **kw)
            rows.append(dict(A=A, case=name, res=r))
            print('A %.1e %-18s ' % (A, name) + ' '.join('%.0fus:%.5f' % (x['T'] * 1e-3, x['F']) for x in r), flush=True)
        for fcut in (1e2, 1e3, 1e4):
            nzh = noise(A, n, dt, nreal, f_cut=fcut)
            for name, kw in (('track<%.0e Hz' % fcut, dict(f01=f01)),
                             ('track<%.0e + lock 2.5' % fcut, dict(f01=f01, Omega=2.5e-3))):
                r = run(nzh, dt, Ts, gt=gt, gp=gp, **kw)
                rows.append(dict(A=A, case=name, res=r))
                print('A %.1e %-18s ' % (A, name) + ' '.join('%.0fus:%.5f' % (x['T'] * 1e-3, x['F']) for x in r), flush=True)
    (fc.OUT / 'dephasing_ideas.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
