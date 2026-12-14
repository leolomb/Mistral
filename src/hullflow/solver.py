"""Solveur d'écoulement potentiel à surface libre par méthode de panneaux.

Modèle linéaire (type ICARE / Rankine) :
- panneaux sources de Rankine (potentiel 1/(4 pi R)) à densité constante,
  disposés sur la carène mouillée et sur un maillage de la surface libre z = 0 ;
- condition de Neumann sur la carène : dPhi/dn = 0 (terme propre -1/2) ;
- condition de surface libre linéarisée (Kelvin) sur z = 0, avec eta éliminée :
      k0 dphi/dz + d2phi/dx2 = 0,   k0 = g / U^2
  la dérivée seconde en x étant évaluée par différences finies centrées sur la
  grille structurée de la surface libre. Le potentiel propre d'un panneau
  rectangulaire en son centre est pris analytiquement (valeur finie).

L'élévation de la surface libre est retrouvée a posteriori : eta = -(U/g) dphi/dx.

Conventions : axe x vers l'amont (le navire avance vers +x, l'écoulement relatif
est selon -x et le sillage s'étend vers les x décroissants), axe y vers bâbord,
z vers le haut, surface libre au repos z = 0, carène sous z = 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Mesh

G_ACC = 9.81
_FOUR_PI = 4.0 * np.pi


@dataclass
class FreeSurface:
    """Maillage structuré de la surface libre : panneaux rectangulaires en z = 0.

    Centres en (xs[ix], ys[iy], 0), index aplati i = iy * nx + ix. La dérivée
    d2/dx2 utilise les voisins ix +/- 1 de la même rangée iy.
    """

    xs: np.ndarray
    ys: np.ndarray
    dx: float
    dy: float
    keep: np.ndarray

    @property
    def nx(self) -> int:
        return len(self.xs)

    @property
    def ny(self) -> int:
        return len(self.ys)

    @property
    def n(self) -> int:
        return int(self.keep.sum())

    def centers(self) -> np.ndarray:
        ix, iy = np.meshgrid(np.arange(self.nx), np.arange(self.ny), indexing="xy")
        ixf, iyf = ix.ravel()[self.keep], iy.ravel()[self.keep]
        return np.stack([self.xs[ixf], self.ys[iyf], np.zeros(self.n)], axis=1)

    def x_neighbors(self) -> tuple[np.ndarray, np.ndarray]:
        """Indices (liste aplatie des panneaux conservés) des voisins x -1 / +1."""
        ix, iy = np.meshgrid(np.arange(self.nx), np.arange(self.ny), indexing="xy")
        flat = (iy.ravel() * self.nx + ix.ravel())[self.keep]
        inv = np.full(self.nx * self.ny, -1, dtype=int)
        inv[flat] = np.arange(self.n)
        left = np.full(self.n, -1, dtype=int)
        right = np.full(self.n, -1, dtype=int)
        for i in range(self.n):
            f = flat[i]
            ixx, iyy = f % self.nx, f // self.nx
            if ixx > 0:
                left[i] = inv[iyy * self.nx + ixx - 1]
            if ixx < self.nx - 1:
                right[i] = inv[iyy * self.nx + ixx + 1]
        return left, right

    def self_potential(self) -> float:
        """Potentiel propre d'un panneau rectangulaire (dx, dy) en son centre."""
        a, b = self.dx, self.dy
        return float(2.0 * (a * np.log((b + np.hypot(a, b)) / a)
                            + b * np.log((a + np.hypot(a, b)) / b)) / _FOUR_PI)


def point_in_polygon(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Test point-in-polygon (ray casting) pour des points (N,2) et un polygone (M,2)."""
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    x1, y1 = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(poly[:, 0], -1), np.roll(poly[:, 1], -1)
    for j in range(len(poly)):
        cond = (y1[j] > y) != (y2[j] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (x2[j] - x1[j]) * (y - y1[j]) / (y2[j] - y1[j]) + x1[j]
        inside ^= cond & (x < xint)
    return inside


def waterline_polygon(mesh: Mesh, z: float = 0.0, tol: float = 1e-6) -> np.ndarray:
    """Polygone (x, y) de la ligne de flottaison d'un maillage à la cote z."""
    lo, hi = mesh.bounds()
    zc = min(max(z, lo[2] + tol), hi[2] - tol)
    v = mesh.vertices
    pts = []
    for tri in mesh.faces:
        zs = v[tri, 2]
        if zs.max() < zc or zs.min() > zc:
            continue
        for a, b in ((0, 1), (1, 2), (2, 0)):
            za, zb = zs[a], zs[b]
            if (za - zc) * (zb - zc) < 0:
                t = (zc - za) / (zb - za)
                p = v[tri[a]] + t * (v[tri[b]] - v[tri[a]])
                pts.append(p[:2])
    pts = np.asarray(pts)
    if len(pts) < 3:
        return np.zeros((0, 2))
    order = np.argsort(np.arctan2(pts[:, 1] - pts[:, 1].mean(), pts[:, 0] - pts[:, 0].mean()))
    return pts[order]


def make_free_surface(mesh: Mesh, nx: int = 40, ny: int = 16,
                      x_upstream: float | None = None,
                      x_downstream: float | None = None,
                      y_half: float | None = None,
                      exclude_hull: bool = True) -> FreeSurface:
    """Maillage structuré de la surface libre autour de la carène."""
    lo, hi = mesh.bounds()
    L = hi[0] - lo[0]
    B = hi[1] - lo[1]
    # x vers l'amont : le sillage (aval) est vers les x décroissants
    x0 = lo[0] - (3.0 * L if x_downstream is None else x_downstream)
    x1 = hi[0] + (0.5 * L if x_upstream is None else x_upstream)
    yh = 1.5 * B if y_half is None else y_half
    xs = np.linspace(x0, x1, nx + 1)
    xs = 0.5 * (xs[:-1] + xs[1:])
    ys = np.linspace(-yh, yh, ny + 1)
    ys = 0.5 * (ys[:-1] + ys[1:])
    ix, iy = np.meshgrid(np.arange(len(xs)), np.arange(len(ys)), indexing="xy")
    centers2d = np.stack([xs[ix].ravel(), ys[iy].ravel()], axis=1)
    keep = np.ones(len(centers2d), dtype=bool)
    if exclude_hull:
        poly = waterline_polygon(mesh)
        if len(poly) >= 3:
            keep = ~point_in_polygon(centers2d, poly)
    return FreeSurface(xs=xs, ys=ys, dx=float(xs[1] - xs[0]), dy=float(ys[1] - ys[0]), keep=keep)


def _pairwise(fields: np.ndarray, sources: np.ndarray):
    d = fields[:, None, :] - sources[None, :, :]
    r = np.linalg.norm(d, axis=-1)
    return d, r


@dataclass
class Solution:
    speed: float
    k0: float
    sigma_hull: np.ndarray
    sigma_fs: np.ndarray
    hull: Mesh
    fs: FreeSurface
    rho: float
    g: float

    def hull_centroids(self) -> np.ndarray:
        return self.hull.centroids()

    def _sources(self) -> tuple[np.ndarray, np.ndarray]:
        src = np.vstack([self.hull.centroids(), self.fs.centers()])
        sig = np.concatenate([self.sigma_hull, self.sigma_fs])
        return src, sig

    def disturbance_gradient(self, points: np.ndarray) -> np.ndarray:
        """Gradient du potentiel perturbé aux points (N, 3) (terme propre nul)."""
        points = np.atleast_2d(points)
        src, sig = self._sources()
        d, r = _pairwise(points, src)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = sig[None, :] / (_FOUR_PI * r**3)
        w = np.where(np.isfinite(w), w, 0.0)
        return -np.einsum("nm,nmk->nk", w, d)

    def disturbance_potential(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        src, sig = self._sources()
        _, r = _pairwise(points, src)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = sig[None, :] / (_FOUR_PI * r)
        return np.where(np.isfinite(g), g, 0.0).sum(axis=1)

    def hull_pressure_coefficient(self, linear: bool = True) -> np.ndarray:
        c = self.hull.centroids()
        grad = self.disturbance_gradient(c)
        if linear:
            return 2.0 * grad[:, 0] / self.speed
        u = -self.speed + grad[:, 0]
        return 1.0 - (u**2 + grad[:, 1]**2 + grad[:, 2]**2) / self.speed**2

    def free_surface_elevation(self) -> np.ndarray:
        """Élévation eta = -(U/g) dphi/dx aux centres des panneaux de surface libre."""
        grad = self.disturbance_gradient(self.fs.centers())
        return self.speed * grad[:, 0] / self.g

    def wave_resistance(self) -> float:
        """Résistance de vague par intégration de la pression linéaire sur la carène."""
        c = self.hull.centroids()
        n = self.hull.normals()
        areas = self.hull.triangle_areas()
        grad = self.disturbance_gradient(c)
        p = -self.rho * self.speed * grad[:, 0]
        return float(-np.sum(p * n[:, 0] * areas))


def solve(mesh: Mesh, speed: float, fs: FreeSurface | None = None,
          rho: float = 1025.0, g: float = G_ACC,
          nx_fs: int = 40, ny_fs: int = 16) -> Solution:
    """Résout l'écoulement potentiel à surface libre autour de la carène `mesh`.

    La carène doit être un maillage fermé orienté vers l'extérieur ; seule la
    partie mouillée (centroïdes sous z = 0) est utilisée comme panneaux de carène.
    """
    hull = mesh.merged().orient_outward().wetted(0.0)
    if len(hull.faces) == 0:
        raise ValueError("Aucune face mouillée sous z = 0 : vérifiez l'orientation de la carène")
    if fs is None:
        fs = make_free_surface(mesh, nx=nx_fs, ny=ny_fs)

    ch = hull.centroids()
    nh = len(ch)
    cf = fs.centers()
    nf = len(cf)
    n_hull_n = hull.normals()
    k0 = g / speed**2

    src = np.vstack([ch, cf])
    ns = nh + nf
    n = nh + nf
    A = np.zeros((n, n))
    b = np.zeros(n)

    # --- lignes carène : condition de Neumann dPhi/dn = 0 ---
    d, r = _pairwise(ch, src)
    with np.errstate(divide="ignore", invalid="ignore"):
        dGdn = -np.einsum("nmj,nj->nm", d, n_hull_n) / (_FOUR_PI * r**3)
    dGdn = np.where(np.isfinite(dGdn), dGdn, 0.0)
    A[:nh, :] = dGdn
    A[:nh, :nh][np.diag_indices(nh)] = -0.5
    b[:nh] = speed * n_hull_n[:, 0]

    # --- lignes surface libre : k0 dphi/dz + d2phi/dx2 = 0 ---
    d, r = _pairwise(cf, src)
    with np.errstate(divide="ignore", invalid="ignore"):
        G = 1.0 / (_FOUR_PI * r)
        dGdz = -d[..., 2] / (_FOUR_PI * r**3)
    G = np.where(np.isfinite(G), G, 0.0)
    dGdz = np.where(np.isfinite(dGdz), dGdz, 0.0)
    dGdz[np.arange(nf), nh + np.arange(nf)] = 0.0  # terme propre vertical nul (panneau horizontal)
    A[nh:, :] = k0 * dGdz
    left, right = fs.x_neighbors()
    inv2 = 1.0 / fs.dx**2
    self_g = fs.self_potential()
    for i in range(nf):
        li, ri = left[i], right[i]
        if li >= 0 and ri >= 0:
            A[nh + i, nh + li] += inv2
            A[nh + i, nh + ri] += inv2
            A[nh + i, nh + i] += -2.0 * inv2 * self_g
        elif ri >= 0:
            A[nh + i, nh + ri] += inv2
            A[nh + i, nh + i] += -inv2 * self_g
        elif li >= 0:
            A[nh + i, nh + li] += inv2
            A[nh + i, nh + i] += -inv2 * self_g

    x = np.linalg.solve(A, b)
    return Solution(
        speed=speed, k0=k0,
        sigma_hull=x[:nh], sigma_fs=x[nh:],
        hull=hull, fs=fs, rho=rho, g=g,
    )
