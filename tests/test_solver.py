import numpy as np

from hullflow.geometry import wigley_hull
from hullflow.solver import make_free_surface, solve
from helpers import icosphere


def test_sphere_stagnation_pressure():
    m = icosphere(1.0, (0, 0, -5.0), 2)
    fs = make_free_surface(m, nx=12, ny=6, x_upstream=3, x_downstream=6, y_half=4)
    sol = solve(m, 5.0, fs=fs)
    cp = sol.hull_pressure_coefficient(linear=False)
    assert abs(cp.max() - 1.0) < 0.25


def test_sphere_wave_resistance_decreases_with_depth():
    U = 5.0
    rws = []
    for depth in (2.5, 4.0, 6.0):
        m = icosphere(1.0, (0, 0, -depth), 2)
        fs = make_free_surface(m, nx=30, ny=12, x_upstream=4, x_downstream=8, y_half=6)
        sol = solve(m, U, fs=fs)
        rws.append(sol.wave_resistance())
    assert rws[0] > 0
    assert rws[0] > rws[1] > rws[2]


def test_wigley_solve_is_finite_and_stable():
    m = wigley_hull(100.0, 10.0, 6.6667, nx=15, nz=5)
    fs = make_free_surface(m, nx=40, ny=14)
    sol = solve(m, 9.4, fs=fs)
    assert np.all(np.isfinite(sol.sigma_hull))
    assert np.all(np.isfinite(sol.sigma_fs))
    eta = sol.free_surface_elevation()
    assert np.all(np.isfinite(eta))
    assert np.abs(eta).max() < 10.0  # élévation raisonnable (< 10 m pour L=100)
    assert np.isfinite(sol.wave_resistance())


def test_free_surface_excludes_hull():
    m = wigley_hull(100.0, 10.0, 6.6667, nx=11, nz=5)
    fs = make_free_surface(m, nx=20, ny=8)
    c = fs.centers()
    assert np.all(np.abs(c[:, 2]) == 0.0)
    assert fs.n < fs.nx * fs.ny  # des panneaux sont exclus sous la carène
