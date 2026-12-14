"""Export VTK legacy (ASCII) des résultats : panneaux de carène et surface libre."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import Mesh
from .solver import Solution


def _write_polygons(path: Path, vertices: np.ndarray, faces: np.ndarray,
                    cell_scalars: dict[str, np.ndarray]) -> None:
    n = len(vertices)
    m = len(faces)
    lines = [
        "# vtk DataFile Version 3.0",
        "hullflow",
        "ASCII",
        "DATASET POLYDATA",
        f"POINTS {n} float",
    ]
    for v in vertices:
        lines.append(f"{v[0]:.6e} {v[1]:.6e} {v[2]:.6e}")
    lines.append(f"POLYGONS {m} {m * 4}")
    for f in faces:
        lines.append(f"3 {f[0]} {f[1]} {f[2]}")
    lines.append(f"CELL_DATA {m}")
    for name, vals in cell_scalars.items():
        lines.append(f"SCALARS {name} float 1")
        lines.append("LOOKUP_TABLE default")
        for x in vals:
            lines.append(f"{x:.6e}")
    path.write_text("\n".join(lines) + "\n")


def write_solution_vtk(sol: Solution, path: str | Path) -> None:
    """Écrit la carène (Cp) et la surface libre (eta) dans un fichier VTK."""
    hull = sol.hull
    cp = sol.hull_pressure_coefficient(linear=True)
    fs = sol.fs
    eta = sol.free_surface_elevation()
    cf = fs.centers()
    # maillage de la surface libre : rectangles -> 2 triangles
    nx, ny = fs.nx, fs.ny
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    flat = (iy.ravel() * nx + ix.ravel())
    inv = np.full(nx * ny, -1, dtype=int)
    inv[flat[fs.keep]] = np.arange(fs.n)
    verts = [cf]
    faces = []
    eta_cell = []
    for i in range(fs.n):
        f = flat[fs.keep][i]
        ixx, iyy = f % nx, f // nx
        if ixx < nx - 1 and iyy < ny - 1:
            a = inv[iyy * nx + ixx]
            b = inv[iyy * nx + ixx + 1]
            c = inv[(iyy + 1) * nx + ixx + 1]
            d = inv[(iyy + 1) * nx + ixx]
            if min(a, b, c, d) >= 0:
                faces.append([a, b, c])
                faces.append([a, c, d])
                eta_cell.extend([eta[i], eta[i]])
    if faces:
        fs_mesh_verts = np.vstack(verts)
        fs_faces = np.asarray(faces, dtype=np.int64)
        eta_arr = np.asarray(eta_cell)
    else:
        fs_mesh_verts = cf
        fs_faces = np.zeros((0, 3), dtype=np.int64)
        eta_arr = np.zeros(0)

    all_verts = np.vstack([hull.vertices, fs_mesh_verts])
    all_faces = np.vstack([hull.faces, fs_faces + len(hull.vertices)])
    cp_all = np.concatenate([cp, eta_arr])
    _write_polygons(Path(path), all_verts, all_faces, {"Cp_ou_eta": cp_all})
