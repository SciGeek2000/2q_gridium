"""Theory-seeded, robust three-tone X-gate optimisation on ladder spectra.

Conventions
-----------
* Carriers are calibrated per model: each static model uses its own bare
  path transitions (L: 0->2, M: 2->10, H: 1->10) as reference carriers, as an
  experiment would after spectroscopy.  The pulse parameters (amplitudes in
  MHz, detunings in MHz relative to those carriers, phases) are shared across
  models.  Robustness to calibration error is sampled with global carrier
  offsets.
* Objective: mean over samples (model x offset) of the leakage-inclusive
  lab-frame X fidelity, minus an optional amplitude penalty.

Theory seed (ring model)
------------------------
The three tones close two mirror rings 0-2-10-1 and 1-3-11-0 whose links
have identical |G| (parity).  Treating each ring as a resonant 4-level chain
with link Rabi rates Omega_k = A_k |G_k| (sin^2 envelope, area ~ Omega T/2),
a full 0 -> 1 transfer needs comparable link areas of order pi; the seed scans
a common area scale and the closed-loop phase phi_H and keeps the best.

    python -m Simulations.ThreeToneGate.optimize sin2 --rungs fast --T 306.19
    python -m Simulations.ThreeToneGate.optimize rich --rungs fast,base --T 200 --init <json>
    python -m Simulations.ThreeToneGate.optimize validate --rungs best --pulse <json>
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from Simulations.ThreeToneGate import ladder
from Simulations.ThreeToneGate.pulses import (PATH, TONES, LabProblem, Model,
                                              PulseParam, RWAProblem,
                                              lab_propagate)

OUT = ladder.ROOT / 'Figures' / 'ThreeToneGate' / 'pulses'


_WORKER_PROBLEMS = None


def _worker_init(problems):
    """Spawned worker: single-threaded BLAS (the parallelism is over samples)."""
    global _WORKER_PROBLEMS
    _WORKER_PROBLEMS = problems


def _worker_eval(args):
    i, param, x = args
    r, g = _WORKER_PROBLEMS[i].fidelity_and_grad(param, x)
    return r['Fobj'], g


def load_models(rungs, nlev=None):
    models = []
    for r in rungs:
        d = ladder.load(r)
        models.append(Model.from_arrays(d['E'], d['G'], nlev=nlev, name=r))
    return models


class Objective:
    def __init__(self, models, param, offsets_MHz=(0.0,), nt=None, win=0.4,
                 penalty=0.0, engine='lab', dt=0.01, metric='vz', workers=1):
        self.param = param
        self.metric = metric
        T = param.T
        nt = int(np.ceil(T / 0.15)) if nt is None else nt
        self.problems = []
        self.engine = engine
        for m in models:
            for o in offsets_MHz:
                #a common carrier offset on all tones, plus the anti-correlated
                #one that breaks fL + fM - fH = 0 (the sensitive direction)
                offs = [(o, o, o)] if o == 0 else [(o, o, o), (o, o, -o)]
                for off in offs:
                    if engine == 'lab':
                        self.problems.append(LabProblem(
                            m, T, dt=dt, offsets=1e-3 * np.asarray(off),
                            metric=metric))
                    else:
                        self.problems.append(RWAProblem(
                            m, T, nt=nt, win=win, offsets=1e-3 * np.asarray(off),
                            metric=metric))
        self.penalty = penalty
        self.nfev = 0
        self._last = None
        self.pool = None
        workers = min(int(workers), len(self.problems))
        if workers > 1:
            #spawn (not fork: forking after BLAS is initialised can deadlock) with
            #one BLAS thread per worker so workers x threads <= cores
            import multiprocessing as mp
            for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                      'VECLIB_MAXIMUM_THREADS'):
                os.environ[v] = '1'
            self.pool = mp.get_context('spawn').Pool(
                workers, initializer=_worker_init, initargs=(self.problems,))

    def amp_names(self):
        return [i for i, nm in enumerate(self.param.names)
                if nm[0] in 'ab' or nm.startswith('beta')]

    def cached_cost(self, x):
        if self._last is not None and np.array_equal(self._last[0], x):
            return self._last[1]
        return self(x)[0]

    def __call__(self, x):
        self.nfev += 1
        Fs, gs = [], []
        if self.pool is not None:
            out = self.pool.map(_worker_eval,
                                [(i, self.param, x) for i in range(len(self.problems))])
            Fs = [o[0] for o in out]
            gs = [o[1] for o in out]
        else:
            for pr in self.problems:
                r, g = pr.fidelity_and_grad(self.param, x)
                Fs.append(r['Fobj'])
                gs.append(g)
        F = float(np.mean(Fs))
        g = np.mean(gs, axis=0)
        cost = 1.0 - F
        grad = -g
        if self.penalty:
            idx = self.amp_names()
            cost += self.penalty * np.sum(x[idx] ** 2)
            grad[idx] += 2 * self.penalty * x[idx]
        self._last = (np.array(x, copy=True), cost)
        return cost, grad

    def evaluate(self, x):
        rows = []
        for pr in self.problems:
            r = pr.propagate(self.param.envelopes(x, pr.t))
            rows.append(dict(model=pr.model.name,
                             offsets_MHz=(1e3 * (pr.f - pr.model.path_freqs())).round(3).tolist(),
                             F=r['F'], F_vz=r['F_vz'], leak=r['leak'],
                             rel_phase=r['rel_phase']))
        return rows


def theory_seed(model, param, scales=(0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
                phis=np.linspace(-np.pi, np.pi, 8, endpoint=False), nt=None,
                top=1):
    """Scan the three link areas independently and the loop phase.

    Link k has drive-frame Rabi rate 2 pi * 0.5 * 1e-3 a_k |G_k| (rad/ns) at
    the envelope peak; the (1 - cos)/2 envelope has mean 1/2, so the link
    area is A_k = pi * 1e-3 * a_k |G_k| T / 2.  ``scales`` are A_k / pi.
    Returns the best (or the ``top`` best) (F, leak, x, scales, phi_H).
    """
    T = param.T
    absG = np.array([abs(model.G[i, j]) for i, j in PATH.values()])
    pr = RWAProblem(model, T, nt=int(np.ceil(T / 0.3)) if nt is None else nt, win=0.4,
                    metric='vz')
    unit = 2e3 / (absG * T)          #a_k (MHz) giving link area pi
    found = []
    for sL in scales:
        for sM in scales:
            for sH in scales:
                for ph in phis:
                    x = param.zeros()
                    for k, (tone, s) in enumerate(zip(TONES, (sL, sM, sH))):
                        x[param.index['a1_' + tone]] = s * unit[k]
                    if 'phi_H' in param.index:
                        x[param.index['phi_H']] = ph
                    r = pr.propagate(param.envelopes(x, pr.t))
                    found.append((r['F_vz'], r['leak'], x.copy(), (sL, sM, sH), ph))
    found.sort(key=lambda q: -q[0])
    return found[0] if top == 1 else found[:top]


def _print(msg):
    print(msg, flush=True)


def optimise(obj, x0, maxiter=300, log=_print, checkpoint=None):
    """L-BFGS-B; the callback reuses the cached last evaluation (no extra solve)
    and, if ``checkpoint`` is a path, writes the current iterate every 5 steps."""
    t = time.time()
    hist = []

    def cb(xk):
        c = obj.cached_cost(xk)
        hist.append(1 - c)
        if len(hist) % 5 == 0:
            log('  it %d  <F> %.6f  (%.0f s)' % (len(hist), 1 - c, time.time() - t))
            if checkpoint is not None:
                Path(checkpoint).write_text(json.dumps(dict(
                    it=len(hist), F=1 - c, x=np.asarray(xk).tolist(), history=hist)))

    if checkpoint is not None:
        Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
    r = minimize(obj, x0, jac=True, method='L-BFGS-B', callback=cb,
                 options=dict(maxiter=maxiter, gtol=1e-9, ftol=1e-12))
    return r.x, hist, r


def save(name, payload):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / ('%s.json' % name)
    p.write_text(json.dumps(payload, indent=1, default=float))
    print('wrote', p)
    return p


def param_from_dict(d):
    return PulseParam(T=d['T'], nfourier=d['nfourier'], drag=d['drag'],
                      qfourier=d['qfourier'])


def run_sin2(rungs, T, nlev, offsets, tag, maxiter, nseeds=6, dt=0.01, init=None,
             workers=1):
    models = load_models(rungs, nlev)
    param = PulseParam(T=T)
    t = time.time()
    seeds = []
    if init:
        d = json.loads(Path(init).read_text())
        xi = param.embed(param_from_dict(d), np.asarray(d['x']))
        xi[[i for i, nm in enumerate(param.names) if nm[0] in 'ab']] *= d['T'] / T
        seeds.append((np.nan, np.nan, xi, 'init', np.nan))
    if nseeds > 0:
        seeds += theory_seed(models[0], param, top=2 * nseeds)[::2]   #skip phi_H+pi twins
    print('seed scan %.0f s; top seeds (F, leak, areas/pi, phi_H):' % (time.time() - t))
    for q in seeds:
        print('   %.4f %.4f %s %.2f' % (q[0], q[1], q[3], q[4]))
    obj = Objective(models, param, offsets_MHz=offsets, dt=dt, workers=workers)
    print('%d samples, %d workers' % (len(obj.problems), workers), flush=True)
    best = None
    for i, q in enumerate(seeds):
        x, hist, r = optimise(obj, q[2], maxiter=maxiter,
                              checkpoint=OUT / ('%s.seed%d.ckpt.json' % (tag, i)))
        print('  seed %s phi %.2f -> <F> %.6f (%.0f s)' % (q[3], q[4], 1 - r.fun,
                                                          time.time() - t), flush=True)
        if best is None or r.fun < best[2].fun:
            best = (x, hist, r, q)
    x, hist, r, q = best
    F0, L0, s, ph = q[0], q[1], q[3], q[4]
    rows = obj.evaluate(x)
    print('opt <F>=%.6f  nfev=%d' % (np.mean([q['F'] for q in rows]), obj.nfev))
    for q in rows:
        print('  ', q)
    print(json.dumps(param.describe(x), indent=0))
    return save(tag, dict(kind='sin2', T=T, nfourier=1, drag=False, qfourier=False,
                          rungs=rungs, nlev=nlev, offsets_MHz=offsets, dt=dt,
                          engine='lab',
                          seed=dict(F=F0, leak=L0, scale=s, phi_H=ph),
                          x=x.tolist(), params=param.describe(x),
                          history=hist, samples=rows))


def run_rich(rungs, T, nlev, offsets, tag, maxiter, init, nfourier, penalty, seed,
             dt=0.01, workers=1):
    models = load_models(rungs, nlev)
    param = PulseParam(T=T, nfourier=nfourier, drag=True, qfourier=True)
    rng = np.random.default_rng(seed)
    if init:
        d = json.loads(Path(init).read_text())
        p0 = param_from_dict(d)
        x0 = param.embed(p0, np.asarray(d['x']))
        #rescale amplitudes if the gate time changed (keep pulse areas)
        x0[[i for i, nm in enumerate(param.names) if nm[0] in 'ab']] *= d['T'] / T
    else:
        p1 = PulseParam(T=T)
        x0 = param.embed(p1, theory_seed(models[0], p1)[2])
    if seed:
        x0 = x0 + rng.normal(0, 0.5, size=x0.shape) * (np.abs(x0) + 0.5)
    obj = Objective(models, param, offsets_MHz=offsets, penalty=penalty, dt=dt,
                    workers=workers)
    c0, _ = obj(x0)
    print('start <F>=%.6f' % (1 - c0))
    x, hist, r = optimise(obj, x0, maxiter=maxiter, checkpoint=OUT / ('%s.ckpt.json' % tag))
    rows = obj.evaluate(x)
    print('opt <F>=%.6f nfev=%d' % (np.mean([q['F'] for q in rows]), obj.nfev))
    for q in rows:
        print('  ', q)
    return save(tag, dict(kind='rich', T=T, nfourier=nfourier, drag=True, qfourier=True,
                          rungs=rungs, nlev=nlev, offsets_MHz=offsets, penalty=penalty,
                          dt=dt, engine='lab',
                          seed=seed, init=init, x=x.tolist(), params=param.describe(x),
                          history=hist, samples=rows))


def run_validate(rungs, pulse, nlev, dt, offsets):
    d = json.loads(Path(pulse).read_text())
    param = param_from_dict(d)
    x = np.asarray(d['x'])
    rows = []
    for m in load_models(rungs, nlev):
        for o in offsets:
            off = 1e-3 * np.array([o, o, o])
            rwa = RWAProblem(m, param.T, nt=int(np.ceil(param.T / 0.1)), win=0.4,
                             offsets=off)
            r1 = rwa.propagate(param.envelopes(x, rwa.t))
            t = time.time()
            r2 = lab_propagate(m, param, x, offsets=off, dt=dt)
            rows.append(dict(model=m.name, nlev=m.n, offset_MHz=o, F_rwa=r1['F'],
                             leak_rwa=r1['leak'], F_lab=r2['F'], leak_lab=r2['leak'],
                             lab_seconds=time.time() - t,
                             top_pop_lab=np.argsort(r2['pops'][2:].max(axis=1))[::-1][:4].tolist()))
            print(rows[-1], flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('sin2', 'rich', 'validate'):
        s = sub.add_parser(name)
        s.add_argument('--rungs', default='fast')
        s.add_argument('--nlev', type=int, default=None)
        s.add_argument('--offsets', default='0')
        if name != 'validate':
            s.add_argument('--T', type=float, required=True)
            s.add_argument('--tag', default=None)
            s.add_argument('--maxiter', type=int, default=300)
            s.add_argument('--dt', type=float, default=0.01)
            s.add_argument('--workers', type=int,
                           default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
            s.add_argument('--init', default=None)
        if name == 'sin2':
            s.add_argument('--nseeds', type=int, default=6)
        if name == 'rich':
            s.add_argument('--nfourier', type=int, default=3)
            s.add_argument('--penalty', type=float, default=0.0)
            s.add_argument('--seed', type=int, default=0)
        if name == 'validate':
            s.add_argument('--pulse', required=True)
            s.add_argument('--dt', type=float, default=0.005)
    a = ap.parse_args(argv)
    rungs = a.rungs.split(',')
    offs = [float(v) for v in a.offsets.split(',')]
    if a.cmd == 'sin2':
        run_sin2(rungs, a.T, a.nlev, offs, a.tag or 'sin2_T%g_%s' % (a.T, '+'.join(rungs)),
                 a.maxiter, a.nseeds, a.dt, a.init, a.workers)
    elif a.cmd == 'rich':
        run_rich(rungs, a.T, a.nlev, offs,
                 a.tag or 'rich%d_T%g_%s_s%d' % (a.nfourier, a.T, '+'.join(rungs), a.seed),
                 a.maxiter, a.init, a.nfourier, a.penalty, a.seed, a.dt, a.workers)
    else:
        run_validate(rungs, a.pulse, a.nlev, a.dt, offs)


if __name__ == '__main__':
    main()
