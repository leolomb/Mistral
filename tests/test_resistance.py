import numpy as np

from hullflow.geometry import wigley_hull
from hullflow.resistance import (NU_SEAWATER, friction_resistance, ittc57_cf,
                                total_resistance)
from hullflow.solver import make_free_surface, solve


def test_ittc57_known_value():
    cf = ittc57_cf(1.0e9)
    assert abs(cf - 0.075 / 49.0) < 1e-12


def test_friction_resistance_scaling():
    rf1, cf1, re1 = friction_resistance(5.0, 1000.0, 100.0)
    rf2, cf2, re2 = friction_resistance(10.0, 1000.0, 100.0)
    assert re2 == 2 * re1
    assert rf2 > rf1
    assert rf1 == 0.5 * 1025.0 * 25.0 * 1000.0 * cf1


def test_total_resistance_wigley():
    m = wigley_hull(50.0, 5.0, 3.3333, nx=11, nz=5)
    fs = make_free_surface(m, nx=30, ny=10)
    sol = solve(m, 6.0, fs=fs)
    res = total_resistance(sol, length=50.0)
    assert res.wave == sol.wave_resistance()
    assert abs(res.total - (res.wave + res.friction)) < 1e-9
    assert abs(res.froude - 6.0 / np.sqrt(9.81 * 50.0)) < 1e-12
    coeffs = res.coefficients(1025.0)
    assert set(coeffs) == {"Cw", "Cf", "Ct"}
