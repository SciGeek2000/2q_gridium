"""Three-tone pulse engine: exact GRAPE gradient and RWA vs lab agreement."""

import numpy as np

from Simulations.ThreeToneGate.pulses import (Model, PulseParam, RWAProblem,
                                              lab_propagate)


def _toy_model(seed=0):
    """6-level ring with the ACTIVE structure (two degenerate doublets)."""
    E = np.array([0.0, 0.0002, 2.56, 2.5601, 5.52, 5.5205])
    rng = np.random.default_rng(seed)
    G = np.zeros((6, 6), complex)
    for i, j, v in ((0, 2, 2.9), (1, 3, 2.9), (2, 4, 1.0), (3, 5, 1.0),
                    (1, 4, 1.2), (0, 5, 1.2), (0, 1, 0.15), (2, 3, 1.1)):
        G[i, j] = v * np.exp(1j * rng.uniform(0, 2 * np.pi))
    G = G + G.conj().T
    #path indices in pulses.PATH are (0,2), (2,10), (1,10): remap 10 -> 4
    m = Model.from_arrays(E, G)
    return m


def _problem(m, T, nt, param_kw):
    p = PulseParam(T=T, **param_kw)
    f = np.array([m.E[2] - m.E[0], m.E[4] - m.E[2], m.E[4] - m.E[1]])
    return p, RWAProblem(m, T, nt=nt, win=0.3, carriers=f)


def test_grape_gradient_matches_finite_difference():
    m = _toy_model()
    p, prob = _problem(m, 60.0, 400, dict(nfourier=2, drag=True, qfourier=True))
    rng = np.random.default_rng(1)
    x = rng.normal(0, 8, p.size)
    _, g = prob.fidelity_and_grad(p, x)
    h = 1e-5
    for i in range(p.size):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        fd = (prob.propagate(p.envelopes(xp, prob.t))['F']
              - prob.propagate(p.envelopes(xm, prob.t))['F']) / (2 * h)
        assert abs(fd - g[i]) < 1e-6 + 1e-4 * abs(fd), (p.names[i], fd, g[i])


def test_lab_grape_gradient_and_cfm4_agreement():
    from Simulations.ThreeToneGate.pulses import LabProblem
    m = _toy_model(2)
    p = PulseParam(T=20.0, nfourier=2, drag=True, qfourier=True)
    f = np.array([m.E[2] - m.E[0], m.E[4] - m.E[2], m.E[4] - m.E[1]])
    rng = np.random.default_rng(3)
    x = rng.normal(0, 20, p.size)
    for metric, key in (('strict', 'F'), ('vz', 'F_vz')):
        prob = LabProblem(m, p.T, dt=0.004, carriers=f, metric=metric)
        _, g = prob.fidelity_and_grad(p, x)
        h = 1e-5
        for i in range(p.size):
            xp, xm = x.copy(), x.copy()
            xp[i] += h
            xm[i] -= h
            fd = (prob.propagate(p.envelopes(xp, prob.t))[key]
                  - prob.propagate(p.envelopes(xm, prob.t))[key]) / (2 * h)
            assert abs(fd - g[i]) < 1e-6 + 1e-4 * abs(fd), (metric, p.names[i], fd, g[i])
    #midpoint (2nd order) vs CFM4 (4th order): agree as dt -> 0
    ref = lab_propagate(m, p, x, carriers=f, dt=0.002)
    fine = LabProblem(m, p.T, dt=0.0005, carriers=f)
    r = fine.propagate(p.envelopes(x, fine.t))
    assert abs(r['F'] - ref['F']) < 5e-5


def test_rwa_matches_lab_for_weak_drive():
    m = _toy_model()
    p, prob = _problem(m, 200.0, 4000, dict(nfourier=1))
    x = p.zeros()
    x[p.index['a1_L']] = 3.0
    x[p.index['a1_M']] = 6.0
    x[p.index['a1_H']] = 4.0
    r = prob.propagate(p.envelopes(x, prob.t))
    lab = lab_propagate(m, p, x, carriers=prob.f, dt=0.005)
    assert abs(r['F'] - lab['F']) < 5e-3
    assert np.max(np.abs(r['pops'] - lab['pops'])) < 1e-2
