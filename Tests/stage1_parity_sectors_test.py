"""Stage-1 parity-sector solve: same spectrum, definite parity."""

import numpy as np
import pytest

from Simulations.StateTracking import four_mode_states as fm

PHYS = fm.with_caps(dict(EJ=10.0, EC=0.5, EL=0.2, ELK=0.2, EJS=4.0, ECS=8.0,
                         eps_J=0.0, eps_LK=0.0, ng=0.0, phi_ext=0.0,
                         theta_ext=np.pi), 0.0, 1e-3)
CUT = dict(n1max=3, N2=25, L2=18.0, N3=25, L3=22.0, N4=4, nkeep=40)


def test_parity_sectors_match_plain_solve_and_have_definite_parity():
    plain = fm.solve_point(PHYS, CUT, nlev=6)
    sect = fm.solve_point(PHYS, CUT, nlev=6, stage1_parity_sectors=True)
    assert sect.cut_info['max_PHP_minus_H'] < 1e-9
    assert sect.cut_info['n_even'] + sect.cut_info['n_odd'] >= CUT['nkeep']
    #plain eigsh may split near-degenerate pairs slightly; allow 1 MHz
    np.testing.assert_allclose(sect.energies, plain.energies, atol=1e-3)
    np.testing.assert_allclose(np.abs(sect.parity), 1.0, atol=1e-8)


def test_parity_sectors_refuse_parity_breaking_bias():
    #eps_J / eps_LK only rescale inversion-even terms; a flux offset breaks P
    asym = dict(PHYS, phi_ext=0.1)
    with pytest.raises(ValueError):
        fm.solve_point(asym, CUT, nlev=4, stage1_parity_sectors=True)
