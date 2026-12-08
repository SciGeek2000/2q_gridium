"""Tune-up study: start from the symmetric-design pulse and climb on the device.

Scenario
--------
The device has some unknown KITE asymmetry (eps_J, eps_LK).  The
experimentalist

  1. does spectroscopy and sets the three carriers to the device's own path
     transitions (L 0->2, M 2->10, H 1->10) -- the pulse parameters are always
     relative to the device carriers, exactly as in the symmetric training;
  2. sends the symmetric robust pulse (``robust_sin2_T200``) unchanged
     ("naive");
  3. runs a closed-loop, gradient-free optimiser on a measured gate fidelity,
     starting from the naive parameters.

Fidelity metric: virtual-Z (``vz``, frame updates are free).  The strict
metric is reported alongside.  Each asymmetric model is the
``asym_scan`` output (``Figures/ThreeToneGate/asym/<rung>_pXX.npz``),
truncated to ``nlev`` and gauge-fixed like the ladder models.

Strategies (all start from the naive pulse)
-------------------------------------------
  nm9      Nelder-Mead on all 9 sin^2 knobs (3 x amplitude, detuning, phase),
           in natural units (MHz, MHz, rad) scaled to O(1) steps.
  nm5      Nelder-Mead on 5 "physical" knobs: the three amplitudes, the common
           Raman detuning (delta_L, delta_H moved together) and the closure
           detuning (delta_M).  Phases are fixed -- with the vz metric only
           the closed-loop phase matters and it is degenerate with closure.
  spsa9    SPSA on all 9 knobs with a fidelity read-out noise ``--noise``
           (std of the measured infidelity), mimicking a finite-shot
           experiment.
  grad9    L-BFGS-B with exact gradients (model-based, not experimental);
           this is the reference "true local optimum" near the naive pulse.

Output: Figures/ThreeToneGate/calib/<rung>_pXX.json with the naive F, the
trajectory (best F vs. number of fidelity evaluations) of each strategy and
the final parameters.

    python -m Simulations.ThreeToneGate.calibrate point --idx 16 --rung k320
    python -m Simulations.ThreeToneGate.calibrate collect --rung k320
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from Simulations.ThreeToneGate import asym_scan, ladder
from Simulations.ThreeToneGate.pulses import LabProblem, Model, PulseParam

ROOT = ladder.ROOT
OUT = ROOT / 'Figures' / 'ThreeToneGate' / 'calib'
PULSE = ROOT / 'Figures' / 'ThreeToneGate' / 'pulses' / 'robust_sin2_T200.json'

#knob scales: one "unit" step = 1 MHz amplitude, 0.3 MHz detuning, 0.1 rad
SCALE9 = dict(a1=1.0, delta=0.3, phi=0.1)


def load_pulse(path=PULSE):
    d = json.loads(Path(path).read_text())
    param = PulseParam(T=d['T'], nfourier=d['nfourier'], drag=d['drag'],
                       qfourier=d['qfourier'])
    return param, np.asarray(d['x'], float), d


def load_model(rung, idx, nlev, scan='asym'):
    d = asym_scan.load(rung, idx, scan)
    return Model.from_arrays(d['E'], d['G'], nlev=nlev, name=asym_scan.stem(scan, rung, idx))


class Device:
    """Counts fidelity evaluations ("experiments") and records the best so far."""

    def __init__(self, model, param, dt=0.01, metric='vz', noise=0.0, seed=0):
        self.pr = LabProblem(model, param.T, dt=dt, metric=metric)
        self.param = param
        self.metric = metric
        self.noise = float(noise)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.n = 0
        self.best = (-np.inf, None)
        self.trace = []

    def exact(self, x):
        r = self.pr.propagate(self.param.envelopes(x, self.pr.t))
        return r

    def measure(self, x):
        """One closed-loop evaluation: (noisy) infidelity of the chosen metric."""
        r = self.exact(x)
        F = r['F_vz'] if self.metric == 'vz' else r['F']
        self.n += 1
        if F > self.best[0]:
            self.best = (F, np.array(x, copy=True))
        self.trace.append((self.n, float(self.best[0])))
        return (1.0 - F) + (self.noise * self.rng.standard_normal() if self.noise else 0.0)

    def grad(self, x):
        r, g = self.pr.fidelity_and_grad(self.param, x)
        F = r['Fobj']
        self.n += 1
        if F > self.best[0]:
            self.best = (F, np.array(x, copy=True))
        self.trace.append((self.n, float(self.best[0])))
        return 1.0 - F, -g


def knob_maps(param, x0, which):
    """(to_x, dim): map an O(1) knob vector u to the full pulse vector x."""
    names = param.names
    if which == 9:
        scale = np.array([SCALE9[nm.split('_')[0]] for nm in names])
        return (lambda u: x0 + scale * u), len(names)
    i = param.index
    def to_x(u):
        x = np.array(x0, copy=True)
        x[i['a1_L']] += u[0]
        x[i['a1_M']] += u[1]
        x[i['a1_H']] += u[2]
        x[i['delta_L']] += 0.3 * u[3]
        x[i['delta_H']] += 0.3 * u[3]
        x[i['delta_M']] += 0.3 * u[4]
        return x
    return to_x, 5


def run_nm(dev, to_x, dim, budget, step=0.5):
    simplex = np.vstack([np.zeros(dim)] + [step * e for e in np.eye(dim)])
    minimize(lambda u: dev.measure(to_x(u)), np.zeros(dim), method='Nelder-Mead',
             options=dict(maxfev=budget, initial_simplex=simplex, xatol=1e-3,
                          fatol=1e-7, adaptive=dim > 4))


def run_spsa(dev, to_x, dim, budget, a=0.4, c=0.3, A=20, alpha=0.602, gamma=0.101):
    """Standard SPSA (Spall): 2 measurements per iteration."""
    u = np.zeros(dim)
    #gain normalisation from a first gradient estimate
    k = 0
    while dev.n + 2 <= budget:
        ck = c / (k + 1) ** gamma
        delta = dev.rng.choice((-1.0, 1.0), dim)
        yp = dev.measure(to_x(u + ck * delta))
        ym = dev.measure(to_x(u - ck * delta))
        g = (yp - ym) / (2 * ck) * delta
        if k == 0:
            #scale so the first step moves ~ a in the largest coordinate
            g0 = max(np.max(np.abs(g)), 1e-9)
            a_eff = a * (A + 1) ** alpha / g0
        ak = a_eff / (k + 1 + A) ** alpha
        u = u - ak * g
        k += 1
    #final read-out at the SPSA iterate (counts as one more measurement)
    dev.measure(to_x(u))
    return u


def run_grad(dev, x0, maxiter=200):
    minimize(dev.grad, x0, jac=True, method='L-BFGS-B',
             options=dict(maxiter=maxiter, gtol=1e-10, ftol=1e-13))


def run_point(idx, rung='k320', nlev=56, dt=0.01, budget=400, noise=1e-4,
              strategies=('grad9', 'nm5', 'nm9', 'spsa9'), pulse=PULSE, scan='asym'):
    OUT.mkdir(parents=True, exist_ok=True)
    param, x0, meta = load_pulse(pulse)
    model = load_model(rung, idx, nlev, scan)
    lab = asym_scan.point_label(scan, idx)
    print('scan', scan, 'point', idx, lab, 'nlev', model.n,
          'pulse', Path(pulse).name, flush=True)
    dev = Device(model, param, dt=dt)
    r0 = dev.exact(x0)
    naive = dict(F=r0['F'], F_vz=r0['F_vz'], leak=r0['leak'], rel_phase=r0['rel_phase'])
    print('naive', json.dumps(naive), flush=True)
    res = dict(idx=idx, scan=scan, rung=rung, nlev=model.n, dt=dt,
               pulse=Path(pulse).name, naive=naive, budget=budget, noise=noise,
               path_MHz=(1e3 * model.path_freqs()).tolist(), strategies={}, **lab)
    for s in strategies:
        t = time.time()
        dev = Device(model, param, dt=dt, noise=noise if s.startswith('spsa') else 0.0,
                     seed=idx)
        if s == 'grad9':
            run_grad(dev, x0)
        else:
            to_x, dim = knob_maps(param, x0, int(s[-1]))
            if s.startswith('nm'):
                run_nm(dev, to_x, dim, budget)
            else:
                run_spsa(dev, to_x, dim, budget)
        Fb, xb = dev.best
        rb = dev.exact(xb)
        n999 = next((n for n, F in dev.trace if F >= 0.999), None)
        res['strategies'][s] = dict(
            F_vz=rb['F_vz'], F=rb['F'], leak=rb['leak'], nevals=dev.n,
            evals_to_0999=n999, seconds=time.time() - t,
            trace=dev.trace[::max(1, len(dev.trace) // 200)],
            x=xb.tolist(), dx=(xb - x0).tolist())
        print('%-6s F_vz %.6f  F %.6f  leak %.2e  evals %d  to0.999 %s  %.0f s'
              % (s, rb['F_vz'], rb['F'], rb['leak'], dev.n, n999, time.time() - t),
              flush=True)
        tag = '_'.join(strategies)
        (OUT / ('%s_%s.json' % (asym_scan.stem(scan, rung, idx), tag))).write_text(
            json.dumps(res, indent=1))
    return res


def collect(rung='k320', scan='asym'):
    rows = []
    keys = asym_scan.LABELS[scan]
    print(' '.join('%-8s' % k for k in keys), '%10s %10s | %s' % (
        'naive_vz', 'naive_F', 'strategy: F_vz (evals to 0.999)'))
    for i in range(len(asym_scan.SCANS[scan])):
        files = sorted(OUT.glob('%s_*.json' % asym_scan.stem(scan, rung, i)))
        if not files:
            continue
        r = None
        for f in files:
            ri = json.loads(f.read_text())
            if r is None:
                r = ri
            else:
                r['strategies'].update(ri['strategies'])
        rows.append(r)
        s = '  '.join('%s %.5f (%s)' % (k, v['F_vz'], v['evals_to_0999'])
                      for k, v in r['strategies'].items())
        print(' '.join('%-8g' % r[k] for k in keys), '%10.6f %10.6f | %s' % (
            r['naive']['F_vz'], r['naive']['F'], s))
    name = 'summary_%s.json' % rung if scan == 'asym' else 'summary_%s_%s.json' % (scan, rung)
    (OUT / name).write_text(json.dumps(
        [{k: v for k, v in r.items() if k != 'strategies'}
         | {'strategies': {s: {k: v for k, v in d.items() if k not in ('trace',)}
                           for s, d in r['strategies'].items()}} for r in rows],
        indent=1))
    return rows


def plot(rung='k320', focus=11, out=None, scan='asym'):
    """Three-panel summary: carrier shifts, naive vs tuned F, convergence at ``focus``."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = {r['idx']: r for r in collect(rung, scan)}
    sname = 'scan_%s.json' % rung if scan == 'asym' else 'scan_%s_%s.json' % (scan, rung)
    sc = {r['idx']: r for r in json.loads((asym_scan.OUT / sname).read_text())}
    p0 = sc[0]['path']
    pts = asym_scan.SCANS[scan]
    keys = asym_scan.LABELS[scan]
    #one series per single-parameter sweep (all other coordinates zero)
    series = {}
    for j, k in enumerate(keys):
        others = [m for m in range(len(keys)) if m != j]
        series['%s only' % k] = [i for i, p in enumerate(pts)
                                 if p[j] != 0 and all(p[m] == 0 for m in others)]
    styles = ('-', '--', ':')
    xlabel = 'asymmetry' if scan == 'asym' else 'bias offset (fraction of period)'
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axs[0]
    for (lab, idx), ls in zip(series.items(), styles):
        e = [max(pts[i]) for i in idx]
        for k, c in zip('LMH', ('C0', 'C1', 'C2')):
            ax.plot(e, [sc[i]['path'][k]['f_MHz'] - p0[k]['f_MHz'] for i in idx], c + ls,
                    marker='o', ms=3, label='%s, %s' % (k, lab))
    ax.set_xscale('log'); ax.set_xlabel(xlabel); ax.set_ylabel('carrier shift (MHz)')
    ax.set_title('Tone frequencies (recalibrated by spectroscopy)')
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    ax = axs[1]
    for (lab, idx), ls in zip(series.items(), styles):
        idx = [i for i in idx if i in rows]
        e = [max(pts[i]) for i in idx]
        ax.semilogy(e, [1 - rows[i]['naive']['F_vz'] for i in idx], 'k' + ls, marker='o',
                    label='naive, %s' % lab)
        for s, c in (('nm5', 'C3'), ('grad9', 'C2')):
            ax.semilogy(e, [1 - rows[i]['strategies'][s]['F_vz'] for i in idx], c + ls,
                        marker='s', ms=3, label='%s, %s' % (s, lab))
    if scan == 'asym':
        fit = pts[focus]
        ax.axvline(fit[1], color='0.5', ls=':', lw=1)
        ax.text(fit[1], 2e-2, ' fit eps_LK', color='0.4', fontsize=8)
    ax.axhline(1e-3, color='0.6', lw=0.8)
    ax.set_xscale('log'); ax.set_xlabel(xlabel); ax.set_ylabel('1 - F (virtual Z)')
    ax.set_title('Symmetric pulse on perturbed device: naive vs. tuned')
    ax.legend(fontsize=7); ax.grid(alpha=0.3, which='both')
    ax = axs[2]
    r = rows[focus]
    for s, c in (('grad9', 'C2'), ('nm5', 'C3'), ('nm9', 'C1'), ('spsa9', 'C0')):
        tr = np.array(r['strategies'][s]['trace'])
        ax.semilogy(tr[:, 0], 1 - tr[:, 1], c, lw=2,
                    label='%s (final %.5f)' % (s, r['strategies'][s]['F_vz']))
    ax.axhline(1 - r['naive']['F_vz'], color='k', ls='--', lw=1, label='naive %.4f' % r['naive']['F_vz'])
    ax.axhline(1e-3, color='0.6', lw=0.8)
    ax.set_xlabel('fidelity evaluations (experiments)'); ax.set_ylabel('best 1 - F so far')
    ax.set_xscale('symlog', linthresh=10)
    ax.set_title('Convergence at ' + ', '.join('%s=%g' % kv for kv in zip(keys, pts[focus])))
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which='both')
    fig.tight_layout()
    out = out or OUT / ('tuneup_summary_%s.png' % rung if scan == 'asym'
                        else 'tuneup_summary_%s_%s.png' % (scan, rung))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('wrote', out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('point')
    p.add_argument('--idx', type=int, required=True)
    p.add_argument('--rung', default='k320')
    p.add_argument('--nlev', type=int, default=56)
    p.add_argument('--dt', type=float, default=0.01)
    p.add_argument('--budget', type=int, default=400)
    p.add_argument('--noise', type=float, default=1e-4)
    p.add_argument('--strategies', default='grad9,nm5,nm9,spsa9')
    p.add_argument('--pulse', default=str(PULSE))
    p.add_argument('--scan', default='asym', choices=sorted(asym_scan.SCANS))
    c = sub.add_parser('collect')
    c.add_argument('--rung', default='k320')
    c.add_argument('--scan', default='asym', choices=sorted(asym_scan.SCANS))
    c = sub.add_parser('plot')
    c.add_argument('--rung', default='k320')
    c.add_argument('--focus', type=int, default=11)
    c.add_argument('--scan', default='asym', choices=sorted(asym_scan.SCANS))
    a = ap.parse_args(argv)
    if a.cmd == 'point':
        run_point(a.idx, a.rung, a.nlev, a.dt, a.budget, a.noise,
                  tuple(a.strategies.split(',')), a.pulse, a.scan)
    elif a.cmd == 'plot':
        plot(a.rung, a.focus, scan=a.scan)
    else:
        collect(a.rung, a.scan)


if __name__ == '__main__':
    main()
