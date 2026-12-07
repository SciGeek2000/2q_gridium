"""How does KITE asymmetry deform the three-tone ring?  (tune-up study, step 0)

At the symmetric ACTIVE point the logical doublet is split by f01 ~ 0.1 MHz
and |0>, |1> are parity eigenstates.  Asymmetry (eps_J, eps_LK) breaks the
inversion parity and couples the two members of every doublet, with a matrix
element V ~ eps.  If V >> f01 the asymmetric eigenstates are rotated by up to
45 deg inside each doublet (towards |L>, |R>-like states) and the symmetric
pulse is aimed at the wrong basis; if V << f01 the change is a perturbative
carrier/coupling shift that a few-parameter tune-up can absorb.

Each point is one SLURM array task.  It solves the symmetric reference with
the parity-sector Stage-1 and the asymmetric point with the ordinary Stage-1
(parity is not a symmetry any more) on the same grid, then saves

    Figures/ThreeToneGate/asym/<rung>_p<idx>.npz   E, G, parity, w1, S
    Figures/ThreeToneGate/asym/<rung>_p<idx>.json  summary

with S[s, t] = <sym_s | asym_t> (the asymmetric states are left in the raw
eigh basis: no parity rotation).  E and G have the same layout as the ladder
files, so ``optimize``/``pulses`` can propagate on asymmetric models directly.

    python -m Simulations.ThreeToneGate.asym_scan list
    python -m Simulations.ThreeToneGate.asym_scan point --idx 3 --rung k320
    python -m Simulations.ThreeToneGate.asym_scan collect --rung k320
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from Simulations.Rabi_3Photon import gridium_params as gp
from Simulations.ThreeToneGate import ladder

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Figures' / 'ThreeToneGate' / 'asym'

RING = (0, 1, 2, 3, 10, 11)
#fit (two_cut_fit_summary.json): eps_J = 0.0017, eps_LK = 0.033
POINTS = ([(0.0, 0.0)]
          + [(e, 0.0) for e in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2)]
          + [(0.0, e) for e in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2)]
          + [(0.0017, 0.033), (0.01, 0.01), (0.03, 0.03), (0.1, 0.05)])


def summarise(pt, S):
    E = pt.energies - pt.energies[0]
    G = pt.grid_phi
    A = np.abs(S)
    rot = {}
    for k, (a, b) in {'01': (0, 1), '23': (2, 3), '1011': (10, 11)}.items():
        blk = A[np.ix_((a, b), (a, b))]
        rot[k] = dict(overlap_block=blk.round(5).tolist(),
                      angle_deg=float(np.degrees(np.arctan2(blk[0, 1], blk[0, 0]))),
                      out_of_doublet=float(1 - np.sum(blk[0] ** 2)))
    return dict(levels_MHz=(E[:16] * 1e3).round(4).tolist(),
                f01_MHz=float(E[1] * 1e3),
                path=ladder.path_summary(pt.energies, G),
                absG01=float(abs(G[0, 1])),
                absG_ring=np.abs(G[np.ix_(RING, RING)]).round(4).tolist(),
                parity=np.round(pt.parity[:16], 4).tolist(),
                rotation=rot)


def run_point(idx, rung='k320', nlev=80):
    from Simulations.StateTracking import four_mode_states as fm
    OUT.mkdir(parents=True, exist_ok=True)
    eps_J, eps_LK = POINTS[idx]
    cut = ladder.RUNGS[rung]
    print('point', idx, 'eps_J', eps_J, 'eps_LK', eps_LK, 'rung', rung, cut, flush=True)
    t0 = time.time()
    sym = fm.solve_point(gp.physics(), cut, nlev=nlev, stage1_parity_sectors=True)
    t1 = time.time()
    print('symmetric reference %.0f s' % (t1 - t0), flush=True)
    phys = dict(gp.physics(), eps_J=eps_J, eps_LK=eps_LK)
    #degeneracy_GHz < 0: no parity rotation of near-degenerate groups
    pt = fm.solve_point(phys, cut, nlev=nlev, degeneracy_GHz=-1.0)
    t2 = time.time()
    print('asymmetric point %.0f s' % (t2 - t1), flush=True)
    S = fm.overlap(sym, pt)
    res = summarise(pt, S)
    res.update(idx=idx, eps_J=eps_J, eps_LK=eps_LK, rung=rung, nlev=nlev,
               seconds_sym=t1 - t0, seconds_asym=t2 - t1,
               sym_levels_MHz=((sym.energies[:16] - sym.energies[0]) * 1e3)
               .round(4).tolist())
    stem = OUT / ('%s_p%02d' % (rung, idx))
    np.savez_compressed(str(stem) + '.npz', E=pt.energies, G=pt.grid_phi,
                        parity=pt.parity, w1=pt.w1, S=S)
    Path(str(stem) + '.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('f01_MHz', 'absG01', 'path', 'rotation')}),
          flush=True)
    return res


def load(rung, idx):
    d = np.load(OUT / ('%s_p%02d.npz' % (rung, idx)))
    return dict(E=d['E'], G=d['G'], parity=d['parity'], S=d['S'])


def collect(rung='k320'):
    rows = []
    for i in range(len(POINTS)):
        f = OUT / ('%s_p%02d.json' % (rung, i))
        if not f.exists():
            print('missing', f.name)
            continue
        s = json.loads(f.read_text())
        p = s['path']
        r = s['rotation']
        rows.append(s)
        print('eps_J=%-7g eps_LK=%-7g f01=%9.4f MHz  fL=%9.3f fM=%9.3f fH=%9.3f '
              'mism=%7.3f |G01|=%.3g  rot01=%5.1f rot23=%5.1f rot1011=%5.1f deg'
              % (s['eps_J'], s['eps_LK'], s['f01_MHz'], p['L']['f_MHz'],
                 p['M']['f_MHz'], p['H']['f_MHz'], p['mismatch_MHz'], s['absG01'],
                 r['01']['angle_deg'], r['23']['angle_deg'], r['1011']['angle_deg']))
    (OUT / ('scan_%s.json' % rung)).write_text(json.dumps(rows, indent=1))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('list')
    r = sub.add_parser('point')
    r.add_argument('--idx', type=int, required=True)
    r.add_argument('--rung', default='k320', choices=sorted(ladder.RUNGS))
    r.add_argument('--nlev', type=int, default=80)
    c = sub.add_parser('collect')
    c.add_argument('--rung', default='k320')
    a = ap.parse_args(argv)
    if a.cmd == 'list':
        for i, p in enumerate(POINTS):
            print(i, p)
    elif a.cmd == 'point':
        run_point(a.idx, a.rung, a.nlev)
    else:
        collect(a.rung)


if __name__ == '__main__':
    main()
