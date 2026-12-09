"""Bias offsets scored against X in the SYMMETRIC PARITY basis.

``calibrate``/``bias_fine`` score the gate in the biased device's own
eigenbasis.  Off the protected bias that basis rotates by up to 45 deg into
|L>/|R>-like states, and the three-tone ring is cut, so F -> 1/3.  Here
the target is instead the symmetric design's logical X:

  * states:  |0>, |1> = parity eigenstates of the protected device (the sym
    reference of ``asym_scan``), for every bias;
  * frame:   Schroedinger picture with energies from the ground level, as in
    ``LabProblem`` (strict F); the virtual-Z F additionally absorbs any
    diagonal frame in the parity basis, so the bias-induced off-diagonal
    coupling V (and all other mixing) is part of the error;
  * metrics: strict (no fitted phases) and virtual-Z (Z frame updates in the
    parity basis) leakage-inclusive average gate fidelity, as elsewhere.

The biased Hamiltonian in the sym basis is S diag(E) S^+ (exact k320 points)
or its linear interpolation (``bias_fine``).  Propagation is done in the
eigenbasis of H_bias (exact lab frame, same engine and gradient as
``LabProblem``), with initial states W^+ |sym_0,1> and final map
W (eigen -> parity basis).  Carriers are the device's own path transitions
(spectroscopy), as before.

    python -m Simulations.ThreeToneGate.bias_parity naive
    python -m Simulations.ThreeToneGate.bias_parity tune --idx 0
    python -m Simulations.ThreeToneGate.bias_parity collect
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from Simulations.ThreeToneGate import asym_scan, bias_fine, calibrate
from Simulations.ThreeToneGate.pulses import (TWO_PI, LabProblem, Model, all_metrics,
                                              gate_metric, _step_gradient_matrix)

OUT = asym_scan.OUT
NLEV = 56
FINE = (1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4)


def _gauge_phases(G):
    """Phases of Model.from_arrays' gauge, computed on the sym reference."""
    n = len(G)
    ph = np.ones(n, complex)
    if abs(G[0, 1]) > 1e-12:
        ph[1] = np.conj(G[0, 1]) / abs(G[0, 1])
    for s in range(2, n):
        row = np.array([np.conj(ph[0]) * G[0, s], np.conj(ph[1]) * G[1, s]])
        k = int(np.argmax(np.abs(row)))
        if abs(row[k]) > 1e-12:
            ph[s] = np.conj(row[k]) / abs(row[k])
    return ph


class SymDevice:
    """Biased device written in the (gauge-fixed) symmetric parity basis."""

    def __init__(self, H, G, nlev=NLEV, ph=None, name=''):
        H, G = H[:nlev, :nlev], G[:nlev, :nlev]
        if ph is not None:
            ph = ph[:nlev]
            H = ph.conj()[:, None] * H * ph[None, :]
            G = ph.conj()[:, None] * G * ph[None, :]
        H = 0.5 * (H + H.conj().T)
        H = H - np.real(H[0, 0]) * np.eye(nlev)
        self.H, self.G, self.name = H, 0.5 * (G + G.conj().T), name
        self.Href = np.real(np.diag(H))
        E, W = np.linalg.eigh(H)
        self.E, self.W = E, W
        #device eigen-model (no gauge: the map W carries the phases)
        self.eig = Model(E=E - E[0], G=W.conj().T @ self.G @ W, name=name)
        self.V01 = complex(H[0, 1])

    def problem(self, T, dt=0.01, metric='vz'):
        return ParityLabProblem(self, T, dt=dt, metric=metric)


class ParityLabProblem(LabProblem):
    """LabProblem in the H_bias eigenbasis, scored in the sym parity frame."""

    def __init__(self, dev: SymDevice, T, dt=0.01, metric='vz', carriers=None):
        super().__init__(dev.eig, T, dt=dt, metric=metric, carriers=carriers)
        n = dev.eig.n
        self.psi0 = dev.W.conj().T[:, :2].copy()                    #sym 0, 1 in eig basis
        #eig-basis state -> sym parity basis.  Same (Schroedinger-picture,
        #energies from the ground level) convention as LabProblem, so the
        #strict F is directly comparable; the vz metric is independent of any
        #diagonal frame.  The eig model's energies are E - E[0]; W maps the
        #shifted problem exactly, so no extra phase is needed.
        self.A = dev.W.copy()

    def propagate(self, eps, grad=False):
        n, nt, dt = self.model.n, self.nt, self.dt
        E, G = self.model.E, self.G
        d = self.drive(eps)
        psi = self.psi0.copy()
        if grad:
            Vs = np.empty((nt, n, n), complex)
            ls = np.empty((nt, n))
            store = np.empty((nt + 1, n, 2), complex)
            store[0] = psi
        for m in range(nt):
            H = d[m] * G
            H[np.diag_indices(n)] += E
            lm, Vm = np.linalg.eigh(H)
            psi = Vm @ (np.exp(-1j * TWO_PI * lm * dt)[:, None] * (Vm.conj().T @ psi))
            if grad:
                Vs[m], ls[m], store[m + 1] = Vm, lm, psi
        phi = self.A @ psi
        M = phi[:2]
        out = all_metrics(phi)
        out.update(M=M, pops=np.abs(phi) ** 2)
        if not grad:
            return out
        Fm, Y = gate_metric(M, self.metric)
        out['Fobj'] = Fm
        lam_c = self.A[:2].conj().T @ Y
        gd = np.zeros(nt)
        GT = G.T
        for m in range(nt - 1, -1, -1):
            Vm, lm = Vs[m], ls[m]
            pm = np.exp(-1j * TWO_PI * lm * dt)
            S = _step_gradient_matrix(Vm, lm, pm, store[m], lam_c, dt)
            gd[m] = np.real(np.sum(S * GT)) / 3.0
            lam_c = Vm @ (pm.conj()[:, None] * (Vm.conj().T @ lam_c))
        out['gd'] = gd
        return out


_PH = {}


def ref_phases(rung='k320'):
    if rung not in _PH:
        _, G0 = bias_fine.sym_basis(rung, 0)
        _PH[rung] = _gauge_phases(G0[:NLEV, :NLEV])
    return _PH[rung]


def device_exact(idx, rung='k320'):
    H, G = bias_fine.sym_basis(rung, idx)
    return SymDevice(H, G, ph=ref_phases(rung), name=asym_scan.stem('bias', rung, idx))


_SB = {}


def device_fine(bias, frac, rung='k320'):
    key = (bias, rung)
    if key not in _SB:
        _SB[key] = (bias_fine.sym_basis(rung, 0), bias_fine.sym_basis(rung, bias_fine.REF[bias]))
    (H0, G0), (H1, G1) = _SB[key]
    s = frac / bias_fine.D_REF
    return SymDevice(H0 + s * (H1 - H0), G0 + s * (G1 - G0), ph=ref_phases(rung),
                     name='%s=%g' % (bias, frac))


class Dev(calibrate.Device):
    """calibrate.Device on the parity-frame problem."""

    def __init__(self, sdev, param, dt=0.01, metric='vz'):
        self.pr = sdev.problem(param.T, dt=dt, metric=metric)
        self.param, self.metric, self.noise = param, metric, 0.0
        self.rng = np.random.default_rng(0)
        self.reset()


def eval_naive(sdev, also_eig=True):
    param, x0, _ = calibrate.load_pulse()
    r = Dev(sdev, param).exact(x0)
    out = dict(name=sdev.name, V01_kHz=[1e6 * sdev.V01.real, 1e6 * sdev.V01.imag],
               f01_eig_MHz=float(sdev.eig.E[1] * 1e3),
               parity_F=r['F'], parity_F_vz=r['F_vz'], parity_leak=r['leak'])
    if also_eig:
        m = Model.from_arrays(sdev.eig.E, sdev.eig.G)
        re = calibrate.Device(m, param).exact(x0)
        out.update(eig_F=re['F'], eig_F_vz=re['F_vz'])
    return out


def naive_all():
    rows = []
    for i in range(len(asym_scan.BIAS_POINTS)):
        r = dict(kind='exact', idx=i, **asym_scan.point_label('bias', i),
                 **eval_naive(device_exact(i)))
        rows.append(r)
        print(json.dumps(r), flush=True)
    for b in ('dphi', 'dtheta'):
        for f in FINE:
            r = dict(kind='fine', bias=b, frac=f, **eval_naive(device_fine(b, f)))
            rows.append(r)
            print(json.dumps(r), flush=True)
    (OUT / 'bias_parity_naive.json').write_text(json.dumps(rows, indent=1))
    return rows


#tune-up points: past the naive parity-frame F = 0.999 threshold
TUNE = [('dtheta', f) for f in (2e-5, 5e-5, 1e-4, 1e-3, 3e-3, 1e-2)] + \
       [('dphi', f) for f in (3e-3, 1e-2)]


def tune(i, budget=200, maxiter=60):
    bias, f = TUNE[i]
    if f <= bias_fine.D_REF:
        sdev = device_fine(bias, f)
    else:
        idx = next(k for k, p in enumerate(asym_scan.BIAS_POINTS)
                   if asym_scan.point_label('bias', k)[bias] == f
                   and sum(v != 0 for v in p) == 1)
        sdev = device_exact(idx)
    param, x0, _ = calibrate.load_pulse()
    out = dict(bias=bias, frac=f, **eval_naive(sdev, also_eig=False))
    print('naive', json.dumps(out), flush=True)
    for s in ('nm5', 'grad9'):
        t = time.time()
        dev = Dev(sdev, param)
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
    (OUT / ('bias_parity_tune_%s_%g.json' % (bias, f))).write_text(json.dumps(out, indent=1))
    return out


def collect():
    rows = []
    for bias, f in TUNE:
        p = OUT / ('bias_parity_tune_%s_%g.json' % (bias, f))
        if not p.exists():
            print('missing', p.name)
            continue
        r = json.loads(p.read_text())
        rows.append(r)
        print('%-6s %-7g naive %.5f  nm5 %.5f (%s)  grad9 %.5f'
              % (bias, f, r['parity_F_vz'], r['nm5']['F_vz'], r['nm5']['evals_to_0999'],
                 r['grad9']['F_vz']))
    (OUT / 'bias_parity_tune.json').write_text(json.dumps(rows, indent=1))
    return rows


def check():
    """At the protected point the parity-frame and eigen-frame metrics agree."""
    sdev = device_exact(0)
    print('V01 at protected point (kHz):', 1e6 * abs(sdev.V01))
    print(json.dumps(eval_naive(sdev)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check')
    sub.add_parser('naive')
    t = sub.add_parser('tune')
    t.add_argument('--idx', type=int, required=True)
    sub.add_parser('collect')
    a = ap.parse_args(argv)
    {'check': check, 'naive': naive_all, 'collect': collect}.get(
        a.cmd, lambda: tune(a.idx))()


if __name__ == '__main__':
    main()
