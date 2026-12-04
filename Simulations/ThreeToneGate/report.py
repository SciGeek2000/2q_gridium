"""Tables and figures for the three-tone X-gate study.

    python -m Simulations.ThreeToneGate.report ladder             # rung convergence table
    python -m Simulations.ThreeToneGate.report transfer --pulses a,b --nlev 56
    python -m Simulations.ThreeToneGate.report tscan --prefix robust_sin2_T,robust_rich2_T

Outputs go to Figures/ThreeToneGate/report/.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from Simulations.ThreeToneGate import ladder
from Simulations.ThreeToneGate.optimize import OUT as PULSES, load_models, param_from_dict
from Simulations.ThreeToneGate.pulses import LabProblem

REPORT = ladder.ROOT / 'Figures' / 'ThreeToneGate' / 'report'


def ladder_table(nlev=40, ref='best'):
    """Path carriers, |G| and level deviations of every rung against ``ref``."""
    mref = load_models([ref], nlev)[0]
    Eb = (mref.E - mref.E[0]) * 1e3
    rows = []
    for r in ladder.RUNGS:
        m = load_models([r], nlev)[0]
        meta = json.loads((ladder.OUT / ('%s.json' % r)).read_text())
        E = (m.E - m.E[0]) * 1e3
        G = np.abs(m.G)
        rows.append(dict(rung=r, cutoffs=meta['cutoffs'],
                         stage1_span_GHz=meta['stage1_span_GHz'],
                         f_MHz=(m.path_freqs() * 1e3).round(2).tolist(),
                         G=[round(G[0, 2], 3), round(G[2, 10], 3), round(G[1, 10], 3)],
                         dE_0_12_MHz=float(np.abs(E[:13] - Eb[:13]).max()),
                         dE_12_24_MHz=float(np.abs(E[12:25] - Eb[12:25]).max()),
                         dE_24_40_MHz=float(np.abs(E[24:40] - Eb[24:40]).max())))
    lines = ['| rung | Stage-1 span (GHz) | f_L | f_M | f_H (MHz) | abs G L/M/H | '
             'max dE 0-12 | 12-24 | 24-40 (MHz, vs %s) |' % ref,
             '|---|---|---|---|---|---|---|---|---|']
    for q in rows:
        lines.append('| %s | %.1f | %.2f | %.2f | %.2f | %s | %.1f | %.1f | %.1f |' % (
            q['rung'], q['stage1_span_GHz'], *q['f_MHz'],
            '/'.join('%.2f' % g for g in q['G']),
            q['dE_0_12_MHz'], q['dE_12_24_MHz'], q['dE_24_40_MHz']))
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / 'ladder_table.md').write_text('\n'.join(lines) + '\n')
    (REPORT / 'ladder_table.json').write_text(json.dumps(rows, indent=1))
    print('\n'.join(lines))
    return rows


def _transfer_job(args):
    pf, rung, nlev, dt = args
    d = json.loads((PULSES / ('%s.json' % pf)).read_text())
    p = param_from_dict(d)
    x = np.asarray(d['x'])
    m = load_models([rung], nlev)[0]
    pr = LabProblem(m, p.T, dt=dt)
    o = pr.propagate(p.envelopes(x, pr.t))
    return dict(pulse=pf, rung=rung, F=o['F'], F_vz=o['F_vz'], leak=o['leak'])


def transfer(pulses, rungs=None, nlev=56, dt=0.01, workers=8):
    """Fidelity of each saved pulse on every rung (no re-optimisation)."""
    rungs = list(ladder.RUNGS) if rungs is None else rungs
    tasks = [(p, r, nlev, dt) for p in pulses for r in rungs]
    with mp.get_context('fork').Pool(workers) as P:
        res = P.map(_transfer_job, tasks)
    lines = ['| pulse | ' + ' | '.join(rungs) + ' |', '|---|' + '---|' * len(rungs)]
    for p in pulses:
        lines.append('| %s | ' % p + ' | '.join(
            '%.4f' % q['F'] for q in res if q['pulse'] == p) + ' |')
    REPORT.mkdir(parents=True, exist_ok=True)
    tag = 'transfer_nlev%d' % nlev
    (REPORT / (tag + '.md')).write_text('\n'.join(lines) + '\n')
    (REPORT / (tag + '.json')).write_text(json.dumps(res, indent=1))
    print('\n'.join(lines))
    return res


def tscan(prefixes):
    """Gate time scan of saved optimisation results, one curve per prefix."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    table = []
    for pre in prefixes:
        pts = []
        for f in sorted(PULSES.glob(pre + '*.json')):
            d = json.loads(f.read_text())
            s = d['samples']
            pts.append((d['T'], np.mean([q['F'] for q in s]), min(q['F'] for q in s),
                        max(q['leak'] for q in s), f.stem))
        if not pts:
            continue
        pts.sort()
        T, Fm, Fmin, L, names = zip(*pts)
        ax[0].plot(T, 1 - np.array(Fm), 'o-', label=pre.rstrip('_T') + ' mean')
        ax[0].plot(T, 1 - np.array(Fmin), 'x--', label=pre.rstrip('_T') + ' worst')
        ax[1].plot(T, L, 'o-', label=pre.rstrip('_T'))
        table += [dict(name=n, T=t, F_mean=a, F_worst=b, leak_max=c)
                  for t, a, b, c, n in zip(T, Fm, Fmin, L, names)]
    ax[0].set_yscale('log'); ax[0].set_xlabel('T (ns)'); ax[0].set_ylabel('1 - F')
    ax[1].set_yscale('log'); ax[1].set_xlabel('T (ns)'); ax[1].set_ylabel('max leakage')
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=7)
    fig.suptitle('Three-tone X gate, robust objective (samples: rungs x carrier offsets)')
    fig.tight_layout()
    REPORT.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORT / 'tscan.png', dpi=150)
    (REPORT / 'tscan.json').write_text(json.dumps(table, indent=1))
    for q in table:
        print('%-26s T=%6.1f  <F>=%.5f  worst=%.5f  leak=%.4f' % (
            q['name'], q['T'], q['F_mean'], q['F_worst'], q['leak_max']))
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('ladder'); s.add_argument('--nlev', type=int, default=40)
    s = sub.add_parser('transfer'); s.add_argument('--pulses', required=True)
    s.add_argument('--rungs', default=None); s.add_argument('--nlev', type=int, default=56)
    s.add_argument('--workers', type=int, default=8)
    s = sub.add_parser('tscan'); s.add_argument('--prefix', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'ladder':
        ladder_table(a.nlev)
    elif a.cmd == 'transfer':
        transfer(a.pulses.split(','), a.rungs.split(',') if a.rungs else None,
                 a.nlev, workers=a.workers)
    else:
        tscan(a.prefix.split(','))


if __name__ == '__main__':
    main()
