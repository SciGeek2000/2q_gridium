"""Track ideal one-mode Gridium states adiabatically to the four-mode ACTIVE point.

Path (see plans/adiabatic_ideal_to_four_mode.md)

    J1   ideal IdealGridium  <->  Gridium4Mode in the S23 limit
         (cK = 1/eC = 0, cp = 1/eP = CP_MIN), matched on the global phase
         u = theta3 + theta2/2 (reduced fidelity, parity-restricted Hungarian)
    A0   (optional) EJ: EJ_DEEP -> EJ_active in the S23 limit
    B    cK: 0 -> 1/eps_K   at cp = CP_MIN
    C    cp: CP_MIN -> 1/eps_p
    D    (optional) eps_J, eps_LK: 0 -> (0.10, 0.05)

The ACTIVE point is gridium_params.ACTIVE_PHYSICS (paper regime d,
eps_K=2.5, eps_p=5.5, symmetric, (phi_ext, theta_ext) = (0, pi)).

Run (repo root):
    OPENBLAS_NUM_THREADS=4 python -m Simulations.StateTracking.run_ideal_to_four_mode
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from Simulations.Rabi_3Photon import gridium_params as gp
from Simulations.StateTracking import four_mode_states as fm
from Simulations.StateTracking import ideal_effective as ie
from Simulations.StateTracking import reduced_phase as rp
from Simulations.StateTracking import tracking_core as tc


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Figures' / 'StateTracking'

CP_MIN = 1.0e-3              #eP = 1000: S23 (Born-Oppenheimer) limit for node 4
EJ_DEEP = 20.0               #optional Seg A0 start
EPS_ASYM = (0.10, 0.05)      #optional Seg D end (legacy asymmetry)

#tracking cutoffs: ACTIVE_CUTOFFS_FAST grid at N=51 (~1 min/point); the
#end points are rechecked at larger cutoffs with --cutoffs default/check
CUTOFF_SETS = {
    'track': dict(n1max=4, N2=51, L2=18.0, N3=51, L3=22.0, N4=6, nkeep=120),
    'fast': gp.cutoffs('fast'),
    'default': gp.cutoffs('default'),
    'check': gp.cutoffs('check'),
}


def _active_physics():
    """ACTIVE physics (no eC/eP) and its capacitive targets (cK, cp)."""
    p = dict(gp.ACTIVE_PHYSICS)
    return ({k: p[k] for k in fm.PHYSICAL_KEYS},
            (1.0 / p['eC'], 1.0 / p['eP']))


# ----------------------------------------------------------------- junction J1

def junction(point, ntrack, nideal, fit=False, delta=0.0, log=print):
    """Match S23-limit four-mode states to ideal states (returns dict).

    1. Eq. 2 parameters: paper Table S1 (d), i.e. the paper's own mapping.
       With ``fit``, EC and EL are refitted to four-mode levels 2-5.  This
       is not the default, because level 4/5 is not a GKP excitation (see 3).
       ``delta = 0`` is the comb offset for which the ideal ground doublet is
       degenerate, as the four-mode one is at (phi_ext, theta_ext) = (0, pi).
    2. Conditional fidelities F (reduced_phase.junction_matrices).
    3. Ancestry per four-mode doublet: the ideal doublet with the largest
       doublet-summed F.  The match is NOT one-to-one.  If that ideal doublet
       was already claimed by a lower four-mode doublet, the state is marked
       ``env_excited``: its GKP (phi2) part matches that ideal state, and the
       extra energy sits in phi1/phi3/theta4, which Eq. 2 does not contain.
       Inside a doublet, labels follow parity.
    """
    start = ie.TABLE_S1_EQ2['d']
    if fit:
        params, rms = ie.fit_to_levels(point.energies, start, delta=delta)
    else:
        params = dict(start)
        e = ie.grid_levels(**params, nlev=6, shift=-delta)
        rms = float(np.sqrt(np.mean(((e[2:6] - e[0]) - (point.energies[2:6] - point.energies[0])) ** 2)) * 1e3)
    log('  delta=%.3f  Eq.2 params %s  rms(levels 2-5) %.1f MHz'
        % (delta, {k: round(float(v), 4) for k, v in params.items()}, rms))

    mats = rp.junction_matrices(point, params, list(range(ntrack)), nideal,
                                delta=delta)
    F = mats['F']
    p_ideal = mats['ideal_parity']
    g4 = rp.doublet_groups(point.energies, ntrack)
    gi = rp.doublet_groups(mats['ideal_energies'], nideal)
    W = np.array([[F[np.ix_(list(a), list(b))].sum() / len(b) for b in g4]
                  for a in gi])
    ancestor = -np.ones(ntrack, dtype=int)
    env_excited = np.zeros(ntrack, dtype=bool)
    group_score, claimed = {}, set()
    for c, b in enumerate(g4):                     #ascending energy
        r = int(np.argmax(W[:, c]))
        a = gi[r]
        group_score[b] = float(W[r, c])
        for j in b:
            pj = tc.parity_sector(point.parity[j])
            match = [i for i in a if tc.parity_sector(p_ideal[i]) == pj]
            ancestor[j] = match[0] if match else a[0]
            env_excited[j] = r in claimed
        claimed.add(r)
    out = dict(mats)
    out.update(paper_params=params, fit_rms_MHz=rms, delta=delta,
               ancestor=ancestor, env_excited=env_excited,
               groups_four_mode=g4, groups_ideal=gi,
               group_weight=W, group_score=group_score)
    return out


# ------------------------------------------------------------------- segments

def make_solver(builder, cut, nlev):
    def solve(lam):
        t = time.time()
        pt = fm.solve_point(builder(lam), cut, nlev)
        pt.solve_seconds = time.time() - t
        return pt
    return solve


def segments(active, caps, which):
    cK_act, cp_act = caps
    segs = []
    if 'A0' in which:
        segs.append(('A0: EJ %.0f->%.0f (S23 limit)' % (EJ_DEEP, active['EJ']),
                     lambda lam: fm.with_caps(dict(active, EJ=EJ_DEEP + lam * (active['EJ'] - EJ_DEEP)), 0.0, CP_MIN)))
    if 'B' in which:
        segs.append(('B: 1/eps_K 0->%.3g' % cK_act,
                     lambda lam: fm.with_caps(active, lam * cK_act, CP_MIN)))
    if 'C' in which:
        segs.append(('C: 1/eps_p %.0e->%.3g' % (CP_MIN, cp_act),
                     lambda lam: fm.with_caps(active, cK_act if 'B' in which else 0.0,
                                              CP_MIN + lam * (cp_act - CP_MIN))))
    if 'D' in which:
        segs.append(('D: eps 0->%s' % (EPS_ASYM,),
                     lambda lam: fm.with_caps(dict(active, eps_J=lam * EPS_ASYM[0], eps_LK=lam * EPS_ASYM[1]),
                                              cK_act, cp_act)))
    return segs


# --------------------------------------------------------------------- output

def summarize(tracks, junc, ntrack):
    rows = []
    for name, res in tracks:
        E = res.energies()
        P = res.parities()
        for k, step in enumerate(res.steps):
            G = res.tracked_matrix(k)
            rows.append(dict(
                segment=name, lam=step.lam,
                f_MHz=((E[k] - E[k, 0]) * 1e3).tolist(),
                parity=P[k].round(4).tolist(),
                min_overlap=float(step.assigned_overlap.min()),
                max_ratio=float(step.competitor_ratio.max()),
                flagged=step.flagged,
                abs_G01=float(abs(G[0, 1])),
                abs_G=np.abs(G).round(5).tolist(),
                solve_seconds=getattr(step.point, 'solve_seconds', None)))
    return dict(
        ntrack=ntrack,
        junction=dict(
            paper_params={k: float(v) for k, v in junc['paper_params'].items()},
            fit_rms_MHz=junc['fit_rms_MHz'], delta=junc['delta'],
            ideal_f_MHz=((junc['ideal_energies'] - junc['ideal_energies'][0]) * 1e3).tolist(),
            ideal_parity=np.round(junc['ideal_parity'], 4).tolist(),
            F=junc['F'].round(5).tolist(),
            groups_four_mode=[list(g) for g in junc['groups_four_mode']],
            groups_ideal=[list(g) for g in junc['groups_ideal']],
            group_weight=junc['group_weight'].round(4).tolist(),
            ancestor_of_tracked=junc['ancestor'].tolist(),
            env_excited=junc['env_excited'].tolist()),
        steps=rows)


def segment_axis(name, active, caps):
    """Physical x coordinate of a segment: (lam -> value, axis label, short title).

    Every segment is internally parametrised by lam in [0, 1].  Earlier figures
    concatenated segments on a 0..N 'path' axis.  Here each segment gets its own
    axis showing the parameter that is actually swept.
    """
    cK_act, cp_act = caps
    key = name.split(':')[0].strip()
    if key == 'A0':
        return (lambda lam: EJ_DEEP + lam * (active['EJ'] - EJ_DEEP),
                r'$E_J$ (GHz)', r'A0: $E_J$ sweep (S23 limit)')
    if key == 'B':
        return (lambda lam: lam * cK_act,
                r'$1/\varepsilon_K = C_K/C$ (dimensionless)',
                r'B: switch on $C_K$  ($1/\varepsilon_p$ = %.0e)' % CP_MIN)
    if key == 'C':
        return (lambda lam: CP_MIN + lam * (cp_act - CP_MIN),
                r'$1/\varepsilon_p = C_p/C$ (dimensionless)',
                r'C: switch on $C_p$  ($1/\varepsilon_K$ = %.2g)' % cK_act)
    if key == 'D':
        return (lambda lam: lam * EPS_ASYM[0],
                r'$\epsilon_J$ (dimensionless; $\epsilon_{LK}=%.1f\,\epsilon_J$)'
                % (EPS_ASYM[1] / EPS_ASYM[0]),
                'D: junction/inductor asymmetry')
    return (lambda lam: lam, r'$\lambda$ (dimensionless)', name)


def _segments_from_summary(summary):
    """Group the JSON step rows by segment (order preserved)."""
    out = []
    for name in summary['segments']:
        rows = [r for r in summary['steps'] if r['segment'] == name]
        out.append(dict(
            name=name,
            lam=np.array([r['lam'] for r in rows]),
            f=np.array([r['f_MHz'] for r in rows]),
            parity=np.array([r['parity'] for r in rows]),
            min_overlap=np.array([r['min_overlap'] for r in rows]),
            flagged=np.array([bool(r['flagged']) for r in rows]),
            G01=np.array([r['abs_G01'] for r in rows])))
    return out


def plot(summary, density, path, min_overlap=0.9):
    """Plot the tracking summary (the JSON dict) and the J1 density.

    ``density`` is dict(phi1, phi2, density) or None (that panel is then empty).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    active, caps = _active_physics()
    segs = _segments_from_summary(summary)
    nseg = len(segs)
    ntrack = summary['ntrack']
    junc = summary['junction']
    anc = junc['ancestor_of_tracked']
    env = junc['env_excited']
    cmap = plt.get_cmap('tab20')

    fig = plt.figure(figsize=(19, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.32)
    gs_e = gs[0, :2].subgridspec(1, nseg, wspace=0.06)
    gs_o = gs[1, 0].subgridspec(1, nseg, wspace=0.08)
    gs_g = gs[1, 1].subgridspec(1, nseg, wspace=0.08)
    ax_e = [fig.add_subplot(gs_e[0, i]) for i in range(nseg)]
    ax_o = [fig.add_subplot(gs_o[0, i]) for i in range(nseg)]
    ax_g = [fig.add_subplot(gs_g[0, i]) for i in range(nseg)]
    for axes in (ax_e, ax_o, ax_g):
        for a in axes[1:]:
            a.sharey(axes[0])
            a.tick_params(labelleft=False)
    ax_f = fig.add_subplot(gs[0, 2])
    ax_u = fig.add_subplot(gs[1, 2])

    ax_f01 = []
    for si, seg in enumerate(segs):
        to_x, xlabel, title = segment_axis(seg['name'], active, caps)
        x = to_x(seg['lam'])
        P0 = seg['parity'][0]

        #--- tracked energies
        a = ax_e[si]
        for k in range(ntrack):
            ls = '-' if P0[k] > 0 else '--'
            tag = 'ideal %d%s (P = %+d)' % (anc[k], ' + env' if env[k] else '',
                                           int(np.sign(P0[k])))
            a.plot(x, seg['f'][:, k], ls, color=cmap(k % 20), lw=1.4,
                   label='%d: %s' % (k, tag))
        a.set_title(title, fontsize=10)
        a.set_xlabel(xlabel)
        a.set_xlim(x[0], x[-1])

        #--- tracking quality
        a = ax_o[si]
        a.plot(x, seg['min_overlap'], 'o-', ms=3, color='C0')
        if seg['flagged'].any():
            a.plot(x[seg['flagged']], seg['min_overlap'][seg['flagged']], 'rx', ms=7)
        a.axhline(min_overlap, color='0.4', ls=':', lw=1)
        a.set_xlabel(xlabel, fontsize=8)
        a.set_title(seg['name'].split(':')[0], fontsize=9)

        #--- logical matrix element and splitting
        a = ax_g[si]
        a.plot(x, seg['G01'], 'o-', ms=3, color='C0')
        a2 = a.twinx()
        a2.semilogy(x, np.abs(seg['f'][:, 1]) * 1e3 + 1e-6, 's--', ms=3, color='C3')
        ax_f01.append(a2)
        a.set_xlabel(xlabel, fontsize=8)
        a.set_title(seg['name'].split(':')[0], fontsize=9)

    for a2 in ax_f01[1:]:
        a2.sharey(ax_f01[0])
    for a2 in ax_f01[:-1]:
        a2.tick_params(which='both', labelright=False)
    ax_f01[-1].set_ylabel(r'$f_{01}$ (kHz, log scale)', color='C3')

    ax_e[0].set_ylabel(r'$E_k - E_0$ (MHz)')
    fig.text(0.36, 0.975,
             'Tracked four-mode levels from the S23 limit (left edge, J1) to ACTIVE '
             '(right edge)\ncolour/legend = ideal-Gridium ancestor assigned at J1; '
             'solid = even, dashed = odd parity',
             ha='center', va='top', fontsize=11)
    ax_e[0].legend(fontsize=7, ncol=3, loc='lower left', bbox_to_anchor=(0.0, 0.07),
                   framealpha=0.9)

    ax_o[0].set_ylabel('min |overlap| between steps (dimensionless)')
    ax_o[-1].legend(handles=[
        Line2D([], [], color='C0', marker='o', ms=3,
               label='smallest overlap of any tracked state\nwith its match at the previous step'),
        Line2D([], [], color='r', marker='x', ls='', label='flagged (ambiguous) step'),
        Line2D([], [], color='0.4', ls=':', label='refinement threshold (%.2f)' % min_overlap)],
        fontsize=7, loc='lower right')

    ax_g[0].set_ylabel(r'$|\langle 0|\hat\varphi_{\rm grid}|1\rangle|$ (rad)', color='C0')
    ax_g[-1].legend(handles=[
        Line2D([], [], color='C0', marker='o', ms=3,
               label=r'$|\langle 0|\hat\varphi_{\rm grid}|1\rangle|$ (left axis)'),
        Line2D([], [], color='C3', marker='s', ms=3, ls='--',
               label=r'$f_{01}$ ground-doublet splitting (right axis)')],
        fontsize=7, loc='upper left')

    #--- J1 fidelity matrix
    F = np.array(junc['F'])
    im = ax_f.imshow(F, origin='lower', cmap='viridis', vmin=0, vmax=1)
    ax_f.set_xlabel('four-mode state index at J1 (S23 limit)')
    ax_f.set_ylabel('ideal-Gridium state index')
    ax_f.set_title(r'J1 match: conditional fidelity $F_{ij}$ (fixed $\varphi_1$)', fontsize=10)
    cb = fig.colorbar(im, ax=ax_f, fraction=0.046)
    cb.set_label('fidelity (dimensionless)')

    #--- J1 joint density
    if density is not None:
        phi1, phi2, dens = density['phi1'], density['phi2'], density['density']
        im = ax_u.imshow(dens, origin='lower', aspect='auto', cmap='magma',
                         extent=[phi2[0], phi2[-1], phi1[0], phi1[-1]])
        cb = fig.colorbar(im, ax=ax_u, fraction=0.046)
        cb.set_label('probability density (arb. units)')
    ax_u.set_xlim(-15, 15)
    ax_u.set_xlabel(r'$\varphi_2 = \theta_3 + \theta_2/2$ (rad)')
    ax_u.set_ylabel(r'$\varphi_1$ (rad)')
    ax_u.set_title(r'$|0\rangle + |1\rangle$ density at J1 (S23 limit)', fontsize=10)

    fig.subplots_adjust(top=0.91, bottom=0.06, left=0.05, right=0.97)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _density_path(stem):
    return OUT / (stem + '_junction_density.npz')


def replot(stem):
    """Redraw a figure from its saved JSON (and density npz, recomputed if absent)."""
    with (OUT / (stem + '.json')).open() as fh:
        summary = json.load(fh)
    dpath = _density_path(stem)
    if dpath.exists():
        d = np.load(dpath)
        density = dict(phi1=d['phi1'], phi2=d['phi2'], density=d['density'])
    else:
        print('No saved density; re-solving the J1 point (about a minute)')
        active, _ = _active_physics()
        pt = fm.solve_point(fm.with_caps(active, 0.0, CP_MIN), summary['cutoffs'],
                            max(summary['ntrack'] + 6, 18))
        nideal = len(summary['junction']['ideal_f_MHz'])
        junc = junction(pt, summary['ntrack'], nideal,
                        delta=summary['junction'].get('delta', 0.0))
        density = dict(phi1=junc['phi1'], phi2=junc['phi2'],
                       density=junc['joint'][0] + junc['joint'][1])
        np.savez(dpath, **density)
    plot(summary, density, OUT / (stem + '.png'))
    print('Wrote', (OUT / (stem + '.png')).relative_to(ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--segments', nargs='+', default=['B', 'C'],
                    choices=['A0', 'B', 'C', 'D'])
    ap.add_argument('--cutoffs', default='track', choices=sorted(CUTOFF_SETS))
    ap.add_argument('--ntrack', type=int, default=12)
    ap.add_argument('--nsolve', type=int, default=18,
                    help='levels solved per point (> ntrack, so states can enter)')
    ap.add_argument('--steps', type=int, default=8,
                    help='initial uniform steps per segment (refined adaptively)')
    ap.add_argument('--nideal', type=int, default=16)
    ap.add_argument('--fit', action='store_true',
                    help='refit Eq.2 EC, EL to four-mode levels 2-5 '
                         '(default: paper Table S1 (d) parameters)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--replot', action='store_true',
                    help='only redraw the figure from the saved JSON for --tag')
    ap.add_argument('--junction-only', action='store_true',
                    help='solve only the S23-limit point and report J1')
    args = ap.parse_args(argv)

    if args.replot:
        replot('ideal_to_four_mode_tracking' + ('_' + args.tag if args.tag else ''))
        return None

    cut = CUTOFF_SETS[args.cutoffs]
    active, caps = _active_physics()
    segs = segments(active, caps, args.segments)
    print('cutoffs:', cut)
    if args.junction_only:
        start_params = fm.with_caps(active, 0.0, CP_MIN)
        pt = fm.solve_point(start_params, cut, args.nsolve)
        print('4-mode f (MHz):', np.round((pt.energies - pt.energies[0]) * 1e3, 1).tolist())
        print('4-mode parity:', np.round(pt.parity, 3).tolist())
        junc = junction(pt, args.ntrack, args.nideal, fit=args.fit)
        print('  ideal f (MHz):', np.round((junc['ideal_energies'] - junc['ideal_energies'][0]) * 1e3, 1).tolist())
        print('  ideal parity:', np.round(junc['ideal_parity'], 3).tolist())
        print('  groups 4m / ideal:', junc['groups_four_mode'], junc['groups_ideal'])
        print('  ancestor:', junc['ancestor'].tolist())
        print('  group score:', {str(k): round(v, 3) for k, v in junc['group_score'].items()})
        np.set_printoptions(precision=3, suppress=True, linewidth=160)
        print('  F (rows ideal, cols 4-mode):'); print(junc['F'])
        print('  F column sums:', junc['F'].sum(axis=0).round(3))
        return junc

    tracks = []
    previous = None
    junc = None
    for name, builder in segs:
        print('Segment', name, flush=True)
        solve = make_solver(builder, cut, args.nsolve)
        res = tc.track_path(solve, fm.overlap, np.linspace(0, 1, args.steps + 1),
                            args.ntrack, start=previous,
                            log=lambda s: print(s, flush=True))
        if junc is None:
            print('Junction J1 at the segment start', flush=True)
            junc = junction(res.steps[0].point, args.ntrack, args.nideal,
                            fit=args.fit)
            print('  ideal f (MHz):', np.round((junc['ideal_energies'] - junc['ideal_energies'][0]) * 1e3, 1).tolist())
            print('  4-mode groups:', junc['groups_four_mode'])
            print('  ideal groups :', junc['groups_ideal'])
            print('  ancestor of tracked 0..%d:' % (args.ntrack - 1),
                  junc['ancestor'].tolist())
            print('  doublet score (sum F over group):',
                  {str(k): round(v, 3) for k, v in junc['group_score'].items()})
            print('  F column sums (weight captured by ideal states):',
                  np.round(junc['F'].sum(axis=0), 3).tolist())
        tracks.append((name, res))
        previous = res.steps[-1]

    end = tracks[-1][1].steps[-1]
    G = tracks[-1][1].tracked_matrix(len(tracks[-1][1].steps) - 1)
    print('End point: f (MHz) by tracked label:',
          np.round((end.point.energies[end.assignment] - end.point.energies[end.assignment[0]]) * 1e3, 2).tolist())
    print('End point: energy-order index of tracked labels:', end.assignment.tolist())
    print('End point: |<0|G|1>| tracked = %.4f' % abs(G[0, 1]))

    OUT.mkdir(parents=True, exist_ok=True)
    stem = 'ideal_to_four_mode_tracking' + ('_' + args.tag if args.tag else '')
    summary = summarize(tracks, junc, args.ntrack)
    summary.update(cutoffs=cut, segments=[n for n, _ in segs], cp_min=CP_MIN)
    with (OUT / (stem + '.json')).open('w') as fh:
        json.dump(summary, fh, indent=1, default=float)
    density = dict(phi1=junc['phi1'], phi2=junc['phi2'],
                   density=junc['joint'][0] + junc['joint'][1])
    np.savez(_density_path(stem), **density)
    plot(summary, density, OUT / (stem + '.png'))
    print('Wrote', (OUT / (stem + '.png')).relative_to(ROOT))


if __name__ == '__main__':
    main()
