import numpy as np

from hullflow.geometry import Mesh, load_hull, load_stl, wigley_hull
from hullflow.solver import waterline_polygon
from helpers import icosphere


def test_stl_binary_roundtrip(tmp_path):
    m = icosphere(2.0, (0, 0, -3), 2)
    p = tmp_path / "sphere.stl"
    m.write_stl(p, binary=True)
    m2 = load_stl(p)
    assert len(m2.faces) == len(m.faces)
    assert abs(m2.surface_area() - m.surface_area()) < 1e-6 * m.surface_area()


def test_stl_ascii_roundtrip(tmp_path):
    m = icosphere(1.0, (0, 0, -1), 1)
    p = tmp_path / "sphere_ascii.stl"
    m.write_stl(p, binary=False)
    m2 = load_stl(p)
    assert len(m2.faces) == len(m.faces)


def test_merge_preserves_orientation():
    m = icosphere(1.0, (0, 0, 0), 2)
    assert m.signed_volume() > 0
    mc = m.merged()
    assert mc.signed_volume() > 0
    assert abs(mc.signed_volume() - 4.0 / 3.0 * np.pi) < 0.2


def test_subdivide_quadruples_faces():
    m = icosphere(1.0, (0, 0, 0), 1)
    assert len(m.subdivide(1).faces) == 4 * len(m.faces)


def test_wetted_keeps_only_submerged_faces():
    m = wigley_hull(100.0, 10.0, 6.6667, nx=11, nz=5)
    w = m.wetted(0.0)
    assert len(w.faces) > 0
    assert (w.centroids()[:, 2] < 0).all()


def test_wigley_dimensions():
    m = wigley_hull(100.0, 10.0, 6.6667, nx=21, nz=7)
    lo, hi = m.bounds()
    assert abs((hi[0] - lo[0]) - 100.0) < 1e-9
    assert abs((hi[1] - lo[1]) - 10.0) < 1e-9
    assert abs((hi[2] - lo[2]) - 6.6667) < 1e-9
    assert m.signed_volume() > 0


def test_waterline_polygon():
    m = wigley_hull(100.0, 10.0, 6.6667, nx=11, nz=5)
    poly = waterline_polygon(m)
    assert len(poly) >= 3
    assert np.abs(poly[:, 1]).max() <= 5.0 + 1e-9


def test_load_hull_dispatch(tmp_path):
    m = icosphere(1.0, (0, 0, -2), 1)
    p = tmp_path / "h.stl"
    m.write_stl(p)
    assert len(load_hull(p).faces) == len(m.faces)
    try:
        load_hull(tmp_path / "h.unknown")
    except ValueError:
        pass
    else:
        raise AssertionError("extension inconnue devrait lever ValueError")
