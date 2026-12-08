"""How do device imperfections deform the three-tone ring?  (tune-up study, step 0)

Two scans of the symmetric ACTIVE point, selected with ``--scan``:

``asym``  KITE asymmetry (eps_J, eps_LK) at the protected bias.  This keeps
          the full inversion parity P of the circuit (|PHP - H| ~ 1e-13), so
          the doublets are never mixed; only carriers and |G| shift.
``bias``  Bias offsets of the symmetric circuit from the protected point
          (ng, phi_ext, theta_ext) = (0, 0, pi), each up to 1 % of its period:
              ng        = f            (Cooper-pair charge, period 1)
              phi_ext   = 2 pi f       (flux, period 2 pi)
              theta_ext = pi + 2 pi f
          These DO break P, so the logical doublet (split by f01 ~ 0.1 MHz)
          can be rotated inside itself.

At the symmetric point the logical doublet is split by f01 ~ 0.1 MHz and
|0>, |1> are parity eigenstates.  A P-breaking perturbation couples the two
members of every doublet with a matrix element V.  If V >> f01 the
eigenstates are rotated by up to 45 deg inside each doublet (towards |L>,
|R>-like states) and the symmetric pulse is aimed at the wrong basis; if
V << f01 the change is a perturbative carrier/coupling shift that a
few-parameter tune-up can absorb.

Each point is one SLURM array task.  It solves the symmetric reference with
the parity-sector Stage-1 and the perturbed point with the ordinary Stage-1
on the same grid, then saves

    Figures/ThreeToneGate/asym/<stem>.npz   E, G, parity, w1, S
    Figures/ThreeToneGate/asym/<stem>.json  summary

with S[s, t] = <sym_s | pert_t> (the perturbed states are left in the raw
eigh basis: no parity rotation), and <stem> = ``<rung>_pXX`` (asym) or
``bias_<rung>_pXX`` (bias).  E and G have the same layout as the ladder
files, so ``optimize``/``pulses``/``calibrate`` can propagate on them.

    python -m Simulations.ThreeToneGate.asym_scan list --scan bias
    python -m Simulations.ThreeToneGate.asym_scan point --scan bias --idx 3 --rung k320
    python -m Simulations.ThreeToneGate.asym_scan collect --scan bias --rung k320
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

#bias offsets as fractions of a period: (dng, dphi, dtheta)
BIAS_FRACS = (1e-4, 1e-3, 3e-3, 1e-2)
BIAS_POINTS = ([(0.0, 0.0, 0.0)]
               + [(f, 0.0, 0.0) for f in BIAS_FRACS]
               + [(0.0, f, 0.0) for f in BIAS_FRACS]
               + [(0.0, 0.0, f) for f in BIAS_FRACS]
               + [(3e-3, 3e-3, 3e-3), (1e-2, 1e-2, 1e-2)])

SCANS = {'asym': POINTS, 'bias': BIAS_POINTS}
#keys of the point tuple, per scan (labels in summaries and plots)
LABELS = {'asym': ('eps_J', 'eps_LK'), 'bias': ('dng', 'dphi', 'dtheta')}


def point_label(scan, idx):
    return dict(zip(LABELS[scan], SCANS[scan][idx]))


def overrides(scan, idx):
    """Gridium4Mode physical overrides for one point."""
    p = SCANS[scan][idx]
    if scan == 'asym':
        return dict(eps_J=p[0], eps_LK=p[1])
    dng, dphi, dtheta = p
    return dict(ng=dng, phi_ext=2 * np.pi * dphi, theta_ext=np.pi + 2 * np.pi * dtheta)


def stem(scan, rung, idx):
    return ('%s_p%02d' % (rung, idx)) if scan == 'asym' else ('%s_%s_p%02d' % (scan, rung, idx))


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


def run_point(idx, rung='k320', nlev=80, scan='asym'):
    from Simulations.StateTracking import four_mode_states as fm
    OUT.mkdir(parents=True, exist_ok=True)
    ov = overrides(scan, idx)
    cut = ladder.RUNGS[rung]
    print('scan', scan, 'point', idx, point_label(scan, idx), ov, 'rung', rung, cut,
          flush=True)
    t0 = time.time()
    sym = fm.solve_point(gp.physics(), cut, nlev=nlev, stage1_parity_sectors=True)
    t1 = time.time()
    print('symmetric reference %.0f s' % (t1 - t0), flush=True)
    phys = dict(gp.physics(), **ov)
    #degeneracy_GHz < 0: no parity rotation of near-degenerate groups
    pt = fm.solve_point(phys, cut, nlev=nlev, degeneracy_GHz=-1.0)
    t2 = time.time()
    print('perturbed point %.0f s' % (t2 - t1), flush=True)
    S = fm.overlap(sym, pt)
    res = summarise(pt, S)
    res.update(idx=idx, scan=scan, rung=rung, nlev=nlev, overrides=ov,
               seconds_sym=t1 - t0, seconds_pert=t2 - t1,
               sym_levels_MHz=((sym.energies[:16] - sym.energies[0]) * 1e3)
               .round(4).tolist(), **point_label(scan, idx))
    st = OUT / stem(scan, rung, idx)
    np.savez_compressed(str(st) + '.npz', E=pt.energies, G=pt.grid_phi,
                        parity=pt.parity, w1=pt.w1, S=S)
    Path(str(st) + '.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('f01_MHz', 'absG01', 'path', 'rotation')}),
          flush=True)
    return res


def load(rung, idx, scan='asym'):
    d = np.load(OUT / (stem(scan, rung, idx) + '.npz'))
    return dict(E=d['E'], G=d['G'], parity=d['parity'], S=d['S'])


def collect(rung='k320', scan='asym'):
    rows = []
    for i in range(len(SCANS[scan])):
        f = OUT / (stem(scan, rung, i) + '.json')
        if not f.exists():
            print('missing', f.name)
            continue
        s = json.loads(f.read_text())
        p = s['path']
        r = s['rotation']
        rows.append(s)
        lab = ' '.join('%s=%-7g' % (k, s[k]) for k in LABELS[scan])
        print('%s f01=%9.4f MHz  fL=%9.3f fM=%9.3f fH=%9.3f mism=%7.3f |G01|=%.3g '
              '<P>0,1=%+.3f,%+.3f  rot01=%5.1f rot23=%5.1f rot1011=%5.1f deg'
              % (lab, s['f01_MHz'], p['L']['f_MHz'], p['M']['f_MHz'], p['H']['f_MHz'],
                 p['mismatch_MHz'], s['absG01'], s['parity'][0], s['parity'][1],
                 r['01']['angle_deg'], r['23']['angle_deg'], r['1011']['angle_deg']))
    out = 'scan_%s.json' % rung if scan == 'asym' else 'scan_%s_%s.json' % (scan, rung)
    (OUT / out).write_text(json.dumps(rows, indent=1))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    l = sub.add_parser('list')
    l.add_argument('--scan', default='asym', choices=sorted(SCANS))
    r = sub.add_parser('point')
    r.add_argument('--idx', type=int, required=True)
    r.add_argument('--rung', default='k320', choices=sorted(ladder.RUNGS))
    r.add_argument('--nlev', type=int, default=80)
    r.add_argument('--scan', default='asym', choices=sorted(SCANS))
    c = sub.add_parser('collect')
    c.add_argument('--rung', default='k320')
    c.add_argument('--scan', default='asym', choices=sorted(SCANS))
    a = ap.parse_args(argv)
    if a.cmd == 'list':
        for i in range(len(SCANS[a.scan])):
            print(i, point_label(a.scan, i), overrides(a.scan, i))
    elif a.cmd == 'point':
        run_point(a.idx, a.rung, a.nlev, a.scan)
    else:
        collect(a.rung, a.scan)


if __name__ == '__main__':
    main()
