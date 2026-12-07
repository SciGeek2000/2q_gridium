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


def populations(pulse, rung='best', nlev=80, dt=0.005, offsets_MHz=(0.0, 0.0, 0.0),
                nshow=6, out=None):
    """State populations vs time during the gate (CPhase-notebook style).

    One panel per logical input state (|0>, |1>) showing P(i -> f)(t) for the
    ``nshow`` states with the largest intermediate population, plus the three
    drive envelopes.  Exact lab-frame CFM4 propagation; populations are in the
    static eigenbasis (frame independent)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from Simulations.ThreeToneGate.pulses import TONES, lab_propagate
    d = json.loads((PULSES / ('%s.json' % pulse)).read_text())
    p = param_from_dict(d)
    x = np.asarray(d['x'])
    m = load_models([rung], nlev)[0]
    off = 1e-3 * np.asarray(offsets_MHz, float)
    r = lab_propagate(m, p, x, offsets=off, dt=dt, return_traj=True)
    t = np.array([0.0] + [q[0] for q in r['traj']])
    P0 = np.zeros((m.n, 2)); P0[0, 0] = P0[1, 1] = 1.0
    P = np.array([P0] + [q[1] for q in r['traj']])          #(nt, n, 2)
    E = (m.E - m.E[0])
    fig = plt.figure(figsize=(13, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1])
    summary = {}
    for col in range(2):
        ax = fig.add_subplot(gs[0, col])
        top = np.argsort(P[:, :, col].max(axis=0))[::-1][:nshow]
        for k in sorted(top):
            ax.plot(t, P[:, k, col], lw=2,
                    label=r'$P(%d\rightarrow%d)$  [%.3f GHz]' % (col, k, E[k]))
        leak = 1.0 - P[:, :2, col].sum(axis=1)
        ax.plot(t, leak, 'k--', lw=1.2, label='leakage (outside {0,1})')
        tgt = 1 - col
        ax.text(0.98, 0.95, r'$P(%d\rightarrow%d) = %.6f$' % (col, tgt, P[-1, tgt, col]) +
                '\nleak = %.2e' % leak[-1], ha='right', va='top',
                transform=ax.transAxes, fontsize=12,
                bbox=dict(fc='w', ec='0.7', alpha=0.9))
        ax.set_xlim(0, t[-1]); ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel('Time (ns)'); ax.set_ylabel(r'$P_{i\rightarrow f}$')
        ax.set_title(r'Starting in $|%d\rangle$' % col)
        ax.legend(loc='center left', fontsize=9)
        ax.grid(alpha=0.3)
        summary['from%d' % col] = dict(final={int(k): float(P[-1, k, col]) for k in top},
                                       max={int(k): float(P[:, k, col].max()) for k in top},
                                       leak=float(leak[-1]))
    ax = fig.add_subplot(gs[1, :])
    tt = np.linspace(0, p.T, 801)
    eps = p.envelopes(x, tt)
    for k, tone in enumerate(TONES):
        i, j = {'L': (0, 2), 'M': (2, 10), 'H': (1, 10)}[tone]
        ax.plot(tt, 1e3 * np.abs(eps[k]), lw=2,
                label=r'%s: %d$\leftrightarrow$%d, $f$ = %.4f GHz' % (
                    tone, i, j, m.path_freqs()[k] + off[k]))
    ax.set_xlim(0, p.T); ax.set_xlabel('Time (ns)')
    ax.set_ylabel(r'$|\varepsilon_k(t)|$ (MHz)')
    ax.set_title('Drive envelopes (coefficient of grid_phi)')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.suptitle('%s on %s (%d levels, CFM4 dt=%g ns, offsets %s MHz):  F = %.6f,  '
                 'F_vz = %.6f,  leak = %.2e' % (pulse, rung, nlev, dt,
                                                list(offsets_MHz), r['F'], r['F_vz'],
                                                r['leak']), fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    REPORT.mkdir(parents=True, exist_ok=True)
    out = out or REPORT / ('populations_%s_%s_n%d.png' % (pulse, rung, nlev))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    summary.update(pulse=pulse, rung=rung, nlev=nlev, F=r['F'], F_vz=r['F_vz'],
                   leak=r['leak'], offsets_MHz=list(offsets_MHz))
    Path(str(out).replace('.png', '.json')).write_text(json.dumps(summary, indent=1))
    print('wrote', out, ' F=%.6f leak=%.2e' % (r['F'], r['leak']))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('ladder'); s.add_argument('--nlev', type=int, default=40)
    s = sub.add_parser('transfer'); s.add_argument('--pulses', required=True)
    s.add_argument('--rungs', default=None); s.add_argument('--nlev', type=int, default=56)
    s.add_argument('--workers', type=int, default=8)
    s = sub.add_parser('tscan'); s.add_argument('--prefix', required=True)
    s = sub.add_parser('populations'); s.add_argument('--pulses', required=True)
    s.add_argument('--rung', default='best'); s.add_argument('--nlev', type=int, default=80)
    s.add_argument('--dt', type=float, default=0.005)
    s.add_argument('--offsets', default='0,0,0', help='per-tone carrier offsets (MHz)')
    s.add_argument('--nshow', type=int, default=6)
    a = ap.parse_args(argv)
    if a.cmd == 'populations':
        for pl in a.pulses.split(','):
            populations(pl, a.rung, a.nlev, a.dt,
                        tuple(float(v) for v in a.offsets.split(',')), a.nshow)
        return
    if a.cmd == 'ladder':
        ladder_table(a.nlev)
    elif a.cmd == 'transfer':
        transfer(a.pulses.split(','), a.rungs.split(',') if a.rungs else None,
                 a.nlev, workers=a.workers)
    else:
        tscan(a.prefix.split(','))


if __name__ == '__main__':
    main()
