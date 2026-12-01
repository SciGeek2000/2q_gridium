"""Generic adiabatic state tracking along a one-parameter path.

``track_path(solve, overlap, lambdas, ntrack)`` follows the ``ntrack`` lowest
states of the first point.  At each step it:

* solves the next point (``solve(lam)`` returns an object with ``energies``,
  ``parity`` and optionally ``grid_phi``), keeping more levels than tracked so
  that states can enter from above;
* forms |<tracked_prev | new>| through ``overlap(prev, new)``;
* assigns each tracked state to a new state with a Hungarian match inside each
  parity sector (when parity is exact, opposite-parity levels may truly
  cross, while same-parity levels only avoid each other);
* if any assigned overlap is below ``min_overlap``, or a competitor in the
  same sector is above ``max_ratio`` times the assigned overlap, it inserts
  the midpoint and retries, down to ``min_step``.  Steps that stay ambiguous at
  the minimum step are accepted and flagged.

Only the label permutation is tracked.  Eigenvector signs are fixed
afterwards by the sign of the step overlap (``sign`` per tracked state), so
tracked matrix elements are continuous.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class TrackStep:
    lam: float
    point: object
    assignment: np.ndarray        #tracked label -> index in point
    assigned_overlap: np.ndarray  #|<prev|new>| for each tracked label
    competitor_ratio: np.ndarray
    flagged: bool
    sign: np.ndarray              #complex phase relative to the path start


@dataclass
class TrackResult:
    steps: list = field(default_factory=list)
    refinements: list = field(default_factory=list)

    @property
    def lambdas(self):
        return np.array([s.lam for s in self.steps])

    def energies(self):
        """(nsteps, ntrack) energies of the tracked labels."""
        return np.array([s.point.energies[s.assignment] for s in self.steps])

    def parities(self):
        return np.array([s.point.parity[s.assignment] for s in self.steps])

    def min_overlaps(self):
        return np.array([s.assigned_overlap.min() for s in self.steps])

    def tracked_matrix(self, step, attr='grid_phi'):
        """Operator matrix between tracked labels, sign-aligned along the path."""
        s = self.steps[step]
        M = getattr(s.point, attr)[np.ix_(s.assignment, s.assignment)]
        return np.conj(s.sign)[:, None] * M * s.sign[None, :]


def parity_sector(p):
    return np.where(np.asarray(p) >= 0, 1, -1)


def assign(ov, prev_parity, new_parity, max_ratio):
    """Parity-restricted Hungarian assignment of tracked rows to new columns.

    ``ov`` is |<prev_tracked | new>| with shape (ntrack, nnew), nnew >= ntrack.
    Returns (assignment, assigned overlap, competitor ratio).
    """
    ntrack, nnew = ov.shape
    cost = -np.asarray(ov, dtype=float).copy()
    pp, pn = parity_sector(prev_parity), parity_sector(new_parity)
    cost[pp[:, None] != pn[None, :]] = 1e3      #forbid cross-parity matches
    rows, cols = linear_sum_assignment(cost)
    assignment = np.empty(ntrack, dtype=int)
    assignment[rows] = cols
    assigned = ov[np.arange(ntrack), assignment]
    ratio = np.zeros(ntrack)
    for r in range(ntrack):
        same = np.where(pn == pp[r])[0]
        others = same[same != assignment[r]]
        comp = ov[r, others].max() if len(others) else 0.0
        ratio[r] = comp / max(assigned[r], 1e-15)
    return assignment, assigned, ratio


def track_path(solve, overlap, lambdas, ntrack, min_overlap=0.9,
               max_ratio=0.5, min_step=None, max_refine=6, log=print,
               start=None):
    """Track the lowest ``ntrack`` states along ``lambdas`` (see module doc).

    ``start`` (a TrackStep, e.g. the last step of a previous segment) chains
    segments: its point is used at ``lambdas[0]`` with its labels and signs.
    """
    lambdas = [float(x) for x in lambdas]
    if min_step is None:
        min_step = abs(lambdas[-1] - lambdas[0]) / 2 ** max_refine / max(
            len(lambdas) - 1, 1)
    result = TrackResult()
    if start is None:
        first = solve(lambdas[0])
        if len(first.energies) < ntrack:
            raise ValueError('solve() must return at least ntrack levels.')
        result.steps.append(TrackStep(
            lam=lambdas[0], point=first, assignment=np.arange(ntrack),
            assigned_overlap=np.ones(ntrack),
            competitor_ratio=np.zeros(ntrack),
            flagged=False, sign=np.ones(ntrack, dtype=complex)))
    else:
        result.steps.append(TrackStep(
            lam=lambdas[0], point=start.point, assignment=start.assignment,
            assigned_overlap=np.ones(ntrack),
            competitor_ratio=np.zeros(ntrack), flagged=False,
            sign=start.sign))
    log('  lambda=%.6g  (start)' % lambdas[0])

    pending = list(lambdas[1:])
    cache = {}
    while pending:
        lam = pending[0]
        prev = result.steps[-1]
        new = cache.pop(lam, None) or solve(lam)
        full = overlap(prev.point, new)                    #(nprev, nnew)
        rows = full[prev.assignment, :]
        ov = np.abs(rows)
        a, assigned, ratio = assign(
            ov, prev.point.parity[prev.assignment], new.parity, max_ratio)
        bad = (assigned.min() < min_overlap) or (ratio.max() > max_ratio)
        if bad and abs(lam - prev.lam) > 2 * min_step:
            mid = 0.5 * (lam + prev.lam)
            cache[lam] = new
            pending.insert(0, mid)
            result.refinements.append(mid)
            log('  lambda=%.6g  refine (min ov %.3f, max ratio %.3f) -> %.6g'
                % (lam, assigned.min(), ratio.max(), mid))
            continue
        pending.pop(0)
        step_phase = rows[np.arange(ntrack), a]
        step_phase = step_phase / np.maximum(np.abs(step_phase), 1e-15)
        result.steps.append(TrackStep(
            lam=lam, point=new, assignment=a, assigned_overlap=assigned,
            competitor_ratio=ratio, flagged=bool(bad),
            sign=prev.sign * step_phase))
        log('  lambda=%.6g  min ov %.4f  max ratio %.3f%s'
            % (lam, assigned.min(), ratio.max(), '  FLAGGED' if bad else ''))
    return result
