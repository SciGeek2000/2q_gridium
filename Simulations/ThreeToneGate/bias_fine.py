"""Fine bias-tolerance scan by linear interpolation in the symmetric basis.

The k320 bias scan (``asym_scan --scan bias``) shows that phi_ext and
theta_ext offsets of 1e-4 of a period already rotate the doublets, so the
interesting range is below the scan's smallest point.  For small offsets the
Hamiltonian is linear in the bias, so we rebuild

    H(d) = H0 + (d / d_ref) (H_ref - H0),   G(d) likewise,

in the symmetric-reference eigenbasis, using the overlap S = <sym|pert> saved
by ``asym_scan`` (H_ref = S diag(E_ref) S^+, G_ref = S G_ref S^+), then
diagonalise and propagate the naive pulse (and optionally L-BFGS, ``grad9``)
on each interpolated device.  ``check`` compares the interpolation at
d = d_ref with the exact k320 point.

    python -m Simulations.ThreeToneGate.bias_fine check
    python -m Simulations.ThreeToneGate.bias_fine scan --bias dtheta --grad
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from Simulations.ThreeToneGate import asym_scan, calibrate
from Simulations.ThreeToneGate.pulses import Model

#index of the 1e-4 point and of the zero point in asym_scan.BIAS_POINTS
REF = {'dng': 1, 'dphi': 5, 'dtheta': 9}
D_REF = 1e-4
OUT = asym_scan.OUT


def sym_basis(rung, idx):
    d = asym_scan.load(rung, idx, 'bias')
    S = d['S']
    E = d['E'] - d['E'][0]
    H = (S * E[None, :]) @ S.conj().T
    G = S @ d['G'] @ S.conj().T
    return 0.5 * (H + H.conj().T), 0.5 * (G + G.conj().T)


def interp_model(bias, frac, rung='k320', nlev=56, cache={}):
    key = (bias, rung)
    if key not in cache:
        cache[key] = (sym_basis(rung, 0), sym_basis(rung, REF[bias]))
    (H0, G0), (H1, G1) = cache[key]
    s = frac / D_REF
    H = H0 + s * (H1 - H0)
    G = G0 + s * (G1 - G0)
    E, V = np.linalg.eigh(H)
    Gd = V.conj().T @ G @ V
    return Model.from_arrays(E - E[0], Gd, nlev=nlev, name='%s=%g' % (bias, frac))


def evaluate(model, grad=False):
    param, x0, _ = calibrate.load_pulse()
    dev = calibrate.Device(model, param)
    r = dev.exact(x0)
    out = dict(f01_MHz=float(model.E[1] * 1e3), absG01=float(abs(model.G[0, 1])),
               naive_F_vz=r['F_vz'], naive_F=r['F'])
    if grad:
        dev.reset()
        calibrate.run_grad(dev, x0, maxiter=100)
        rb = dev.exact(dev.best[1])
        out.update(grad9_F_vz=rb['F_vz'], grad9_evals=dev.n)
    return out


#tune-up points (bias, frac): around and past the naive F = 0.999 threshold
TUNE_POINTS = [('dtheta', f) for f in (1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5)] + \
              [('dphi', f) for f in (2e-5, 3e-5, 5e-5, 1e-4)]


def tune(i, budget=400, maxiter=100):
    """naive, grad9 and nm5 on one interpolated device (TUNE_POINTS[i])."""
    import time
    bias, f = TUNE_POINTS[i]
    m = interp_model(bias, f)
    param, x0, _ = calibrate.load_pulse()
    out = dict(bias=bias, frac=f, f01_MHz=float(m.E[1] * 1e3),
               absG01=float(abs(m.G[0, 1])), path_MHz=(1e3 * m.path_freqs()).tolist())
    dev = calibrate.Device(m, param)
    r0 = dev.exact(x0)
    out['naive'] = dict(F_vz=r0['F_vz'], F=r0['F'], leak=r0['leak'])
    for s in ('nm5', 'grad9'):
        t = time.time()
        dev = calibrate.Device(m, param)
        if s == 'grad9':
            calibrate.run_grad(dev, x0, maxiter=maxiter)
        else:
            to_x, dim = calibrate.knob_maps(param, x0, 5)
            calibrate.run_nm(dev, to_x, dim, budget)
        rb = dev.exact(dev.best[1])
        out[s] = dict(F_vz=rb['F_vz'], F=rb['F'], leak=rb['leak'], nevals=dev.n,
                      evals_to_0999=next((n for n, F in dev.trace if F >= 0.999), None),
                      seconds=time.time() - t, dx=(dev.best[1] - x0).tolist())
        print(s, json.dumps({k: v for k, v in out[s].items() if k != 'dx'}), flush=True)
    (OUT / ('bias_fine_tune_%s_%g.json' % (bias, f))).write_text(json.dumps(out, indent=1))
    return out


def collect_tune():
    rows = []
    for bias, f in TUNE_POINTS:
        p = OUT / ('bias_fine_tune_%s_%g.json' % (bias, f))
        if not p.exists():
            print('missing', p.name)
            continue
        r = json.loads(p.read_text())
        rows.append(r)
        print('%-6s %-7g naive %.5f  nm5 %.5f (%s)  grad9 %.5f (%d evals)'
              % (bias, f, r['naive']['F_vz'], r['nm5']['F_vz'], r['nm5']['evals_to_0999'],
                 r['grad9']['F_vz'], r['grad9']['nevals']))
    (OUT / 'bias_fine_tune.json').write_text(json.dumps(rows, indent=1))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check')
    s = sub.add_parser('scan')
    s.add_argument('--bias', choices=sorted(REF), required=True)
    s.add_argument('--grad', action='store_true')
    t = sub.add_parser('tune')
    t.add_argument('--idx', type=int, required=True)
    sub.add_parser('collect')
    a = ap.parse_args(argv)
    if a.cmd == 'tune':
        tune(a.idx)
        return
    if a.cmd == 'collect':
        collect_tune()
        return
    if a.cmd == 'check':
        for b in ('dphi', 'dtheta'):
            m = interp_model(b, D_REF)
            ex = calibrate.load_model('k320', REF[b], 56, 'bias')
            print(b, 'interp f01 %.4f  exact f01 %.4f MHz' % (m.E[1] * 1e3, ex.E[1] * 1e3),
                  'interp', evaluate(m), flush=True)
        return
    fracs = [0, 1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 3e-5, 5e-5, 1e-4]
    rows = []
    for f in fracs:
        r = dict(bias=a.bias, frac=f, **evaluate(interp_model(a.bias, f), a.grad))
        rows.append(r)
        print(json.dumps(r), flush=True)
    (OUT / ('bias_fine_%s.json' % a.bias)).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
