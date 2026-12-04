"""Cutoff ladder of static ACTIVE spectra for three-tone gate work.

Each rung solves the symmetric ACTIVE point (paper regime d, eps_K = 2.5,
eps_p = 5.5, protected bias) with the parity-sector Stage-1 solve and stores,
for the lowest ``nlev`` final states:

    E       energies (GHz, absolute)
    parity  <P> (exactly +-1 with the parity-sector solve)
    G       complex <s|grid_phi|t>
    w1      Stage-1 energies (to see how far the kept Stage-1 space reaches)

Output: Figures/ThreeToneGate/ladder/<rung>.npz plus <rung>.json (summary).

The rungs change one cutoff family at a time from a base, then a combined
"best" rung, so that each controlling quantity (path carriers, path |G|, the
energies of nearby leakage states) can be attributed to a cutoff family.

    python -m Simulations.ThreeToneGate.ladder list
    python -m Simulations.ThreeToneGate.ladder run --rung base
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from Simulations.Rabi_3Photon import gridium_params as gp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Figures' / 'ThreeToneGate' / 'ladder'

#base = ACTIVE_CUTOFFS with n1max = 5 (grid-quality v2: n1max = 4 is
#under-converged at p0; sigma_n1 ~ 1.1)
BASE = dict(n1max=5, N2=81, L2=22.0, N3=81, L3=26.0, N4=8, nkeep=160)

RUNGS = {
    'fast':   dict(n1max=4, N2=61, L2=20.0, N3=61, L3=24.0, N4=6, nkeep=120),
    'base':   dict(BASE),
    'n1m4':   dict(BASE, n1max=4),
    'n1m6':   dict(BASE, n1max=6),
    'N4_12':  dict(BASE, N4=12),
    'k120':   dict(BASE, nkeep=120),
    'k240':   dict(BASE, nkeep=240),
    'k320':   dict(BASE, nkeep=320),
    'N101':   dict(BASE, N2=101, L2=26.0, N3=101, L3=30.0),
    'N61':    dict(BASE, N2=61, L2=20.0, N3=61, L3=24.0),
    'best':   dict(n1max=6, N2=101, L2=26.0, N3=101, L3=30.0, N4=12, nkeep=320),
}

#Emiliano's three-tone path carriers (3O-J) for reference
EMILIANO_CARRIERS_GHz = (2.5578188528877828, 2.9600270704289056,
                         5.517845923316688)


def solve_rung(name, nlev=80, physics=None):
    from Simulations.StateTracking import four_mode_states as fm
    cut = RUNGS[name]
    phys = gp.physics() if physics is None else physics
    t = time.time()
    pt = fm.solve_point(phys, cut, nlev=nlev, stage1_parity_sectors=True)
    dt = time.time() - t
    E = pt.energies
    info = pt.cut_info or {}
    res = dict(rung=name, cutoffs=cut, physics=phys, nlev=int(pt.nlev),
               solve_seconds=dt, max_PHP_minus_H=info.get('max_PHP_minus_H'),
               n_even=info.get('n_even'), n_odd=info.get('n_odd'),
               stage1_span_GHz=float(pt.w1[-1] - pt.w1[0]),
               top_level_GHz=float(E[-1] - E[0]),
               levels_MHz=((E - E[0]) * 1e3).round(4).tolist(),
               parity=np.round(pt.parity, 6).tolist(),
               max_parity_defect=float(np.max(np.abs(np.abs(pt.parity) - 1))))
    return pt, res


def path_summary(E, G, P=None):
    """Carriers / couplings of the 0->2->10->1 ring (and its mirror)."""
    E = np.asarray(E) - E[0]
    pairs = dict(L=(0, 2), M=(2, 10), H=(1, 10), Lm=(1, 3), Mm=(3, 11), Hm=(0, 11))
    out = {}
    for k, (i, j) in pairs.items():
        out[k] = dict(f_MHz=float((E[j] - E[i]) * 1e3), absG=float(abs(G[i, j])))
    out['f01_MHz'] = float((E[1] - E[0]) * 1e3)
    out['mismatch_MHz'] = out['L']['f_MHz'] + out['M']['f_MHz'] - out['H']['f_MHz']
    return out


def run(name, nlev=80):
    OUT.mkdir(parents=True, exist_ok=True)
    print('rung', name, RUNGS[name], flush=True)
    pt, res = solve_rung(name, nlev)
    res['path'] = path_summary(pt.energies, pt.grid_phi)
    np.savez_compressed(OUT / ('%s.npz' % name), E=pt.energies, parity=pt.parity,
                        G=pt.grid_phi, w1=pt.w1)
    (OUT / ('%s.json' % name)).write_text(json.dumps(res, indent=1))
    print('levels MHz', res['levels_MHz'][:16])
    print('top level %.3f GHz, Stage-1 span %.3f GHz, parity defect %.2e, %.0f s'
          % (res['top_level_GHz'], res['stage1_span_GHz'],
             res['max_parity_defect'], res['solve_seconds']))
    print('path', json.dumps(res['path']), flush=True)
    return res


def load(name):
    d = np.load(OUT / ('%s.npz' % name))
    return dict(E=d['E'], parity=d['parity'], G=d['G'], w1=d['w1'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('list')
    r = sub.add_parser('run')
    r.add_argument('--rung', required=True, choices=sorted(RUNGS))
    r.add_argument('--nlev', type=int, default=80)
    a = ap.parse_args(argv)
    if a.cmd == 'list':
        for i, (k, v) in enumerate(RUNGS.items()):
            print(i, k, v)
    else:
        run(a.rung, a.nlev)


if __name__ == '__main__':
    main()
