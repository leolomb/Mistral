from hullflow.geometry import wigley_hull
from hullflow.plotting import plot_free_surface
from hullflow.solver import make_free_surface, solve


def test_plot_free_surface_writes_png(tmp_path):
    m = wigley_hull(20.0, 2.0, 1.3333, nx=11, nz=5)
    fs = make_free_surface(m, nx=24, ny=10)
    sol = solve(m, 3.0, fs=fs)
    out = plot_free_surface(sol, tmp_path / "surface.png", title="test")
    assert out.exists()
    assert out.stat().st_size > 10000
