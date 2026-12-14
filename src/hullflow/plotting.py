"""Visualisation de la surface libre calculée (export PNG, sans affichage écran)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_free_surface(sol, path: str | Path, title: str | None = None) -> Path:
    """Trace l'élévation de vague eta sur la surface libre et sauvegarde un PNG.

    Deux panneaux : vue de dessus (contours de eta + ligne de flottaison) et
    coupe longitudinale au voisinage de y = 0.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation

    from .solver import waterline_polygon

    fs = sol.fs
    cf = fs.centers()
    eta = sol.free_surface_elevation()
    tri = Triangulation(cf[:, 0], cf[:, 1], triangles=_fs_triangles(fs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    vmax = max(np.abs(eta).max(), 1e-12)
    cf1 = ax1.tricontourf(tri, eta, levels=40, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    fig.colorbar(cf1, ax=ax1, label="eta [m]")
    poly = waterline_polygon(sol.hull)
    if len(poly) >= 3:
        ax1.plot(np.r_[poly[:, 0], poly[0, 0]], np.r_[poly[:, 1], poly[0, 1]], "k-", lw=1.5)
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_title("Surface libre (vue de dessus)")
    ax1.set_aspect("equal")

    row = np.abs(cf[:, 1]) < fs.dy
    if row.sum() >= 2:
        xs, es = cf[row, 0], eta[row]
        o = np.argsort(xs)
        ax2.plot(xs[o], es[o], "b-")
    ax2.axhline(0, color="k", lw=0.5)
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("eta [m]")
    ax2.set_title("Coupe longitudinale (y ~ 0)")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _fs_triangles(fs) -> np.ndarray:
    nx, ny = fs.nx, fs.ny
    inv = np.full(nx * ny, -1, dtype=int)
    inv[np.where(fs.keep)[0]] = np.arange(fs.n)
    tris = []
    for i in range(fs.n):
        f = np.where(fs.keep)[0][i]
        ix, iy = f % nx, f // nx
        if ix < nx - 1 and iy < ny - 1:
            a = inv[iy * nx + ix]
            b = inv[iy * nx + ix + 1]
            c = inv[(iy + 1) * nx + ix + 1]
            d = inv[(iy + 1) * nx + ix]
            if min(a, b, c, d) >= 0:
                tris += [[a, b, c], [a, c, d]]
    return np.asarray(tris, dtype=np.int64)
