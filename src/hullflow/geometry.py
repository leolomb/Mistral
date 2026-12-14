"""Géométrie de carène : import STL / STEP / Parasolid, nettoyage et maillage.

Conventions
-----------
- Axe x vers l'aval (l'arrière du navire est en x > 0), axe y sur bâbord,
  axe z vers le haut, surface libre au repos en z = 0.
- La partie mouillée de la carène est sous z = 0.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STL_EXTS = {".stl"}
STEP_EXTS = {".step", ".stp"}
PARASOLID_EXTS = {".x_t", ".x_b", ".parasolid"}


@dataclass
class Mesh:
    """Maillage triangulaire : sommets (N, 3) et faces (M, 3)."""

    vertices: np.ndarray
    faces: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=float).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)

    # ------------------------------------------------------------------
    # Propriétés géométriques
    # ------------------------------------------------------------------
    def triangle_areas(self) -> np.ndarray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    def centroids(self) -> np.ndarray:
        return self.vertices[self.faces].mean(axis=1)

    def normals(self) -> np.ndarray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        norm = np.linalg.norm(n, axis=1)
        norm[norm == 0.0] = 1.0
        return n / norm[:, None]

    def signed_volume(self) -> float:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def surface_area(self) -> float:
        return float(self.triangle_areas().sum())

    def stats(self) -> dict:
        lo, hi = self.bounds()
        return {
            "n_vertices": int(len(self.vertices)),
            "n_faces": int(len(self.faces)),
            "surface_area": self.surface_area(),
            "signed_volume": self.signed_volume(),
            "xmin": float(lo[0]), "xmax": float(hi[0]),
            "ymin": float(lo[1]), "ymax": float(hi[1]),
            "zmin": float(lo[2]), "zmax": float(hi[2]),
        }

    # ------------------------------------------------------------------
    # Nettoyage et remaillage
    # ------------------------------------------------------------------
    def merged(self, tol: float = 1e-9) -> "Mesh":
        """Fusionne les sommets confondus et supprime faces dégénérées/doublons."""
        scale = max(1.0, float(np.abs(self.vertices).max()))
        key = np.round(self.vertices / (tol * scale)).astype(np.int64)
        _, inverse = np.unique(key, axis=0, return_inverse=True)
        verts = self.vertices[np.unique(inverse, return_index=True)[1]]
        faces = inverse[self.faces]
        keep = (
            (faces[:, 0] != faces[:, 1])
            & (faces[:, 1] != faces[:, 2])
            & (faces[:, 0] != faces[:, 2])
        )
        faces = faces[keep]
        _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        faces = faces[np.sort(first)]
        return Mesh(verts, faces, dict(self.metadata))

    def orient_outward(self) -> "Mesh":
        """Inverse les faces pour que le volume signé soit positif (normales sortantes)."""
        if self.signed_volume() < 0:
            return Mesh(self.vertices, self.faces[:, [0, 2, 1]], dict(self.metadata))
        return self

    def clean(self, tol: float = 1e-9) -> "Mesh":
        return self.merged(tol).orient_outward()

    def subdivide(self, levels: int = 1) -> "Mesh":
        """Subdivision simplifiée : chaque triangle est coupé en 4."""
        verts = [v for v in self.vertices]
        faces = self.faces.copy()
        for _ in range(levels):
            mids = {}
            new_faces = []
            for a, b, c in faces:
                def mid(i, j):
                    key = (min(i, j), max(i, j))
                    if key not in mids:
                        mids[key] = len(verts)
                        verts.append((verts[i] + verts[j]) / 2.0)
                    return mids[key]

                ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
                new_faces.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]])
            faces = np.asarray(new_faces, dtype=np.int64)
        return Mesh(np.asarray(verts), faces, dict(self.metadata))

    def wetted(self, z_waterline: float = 0.0) -> "Mesh":
        """Garde les faces dont le centroïde est sous la ligne de flottaison."""
        keep = self.centroids()[:, 2] < z_waterline
        return Mesh(self.vertices, self.faces[keep], dict(self.metadata))

    def translate(self, offset: np.ndarray) -> "Mesh":
        return Mesh(self.vertices + np.asarray(offset, float), self.faces, dict(self.metadata))

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def write_stl(self, path: str | Path, binary: bool = True) -> None:
        path = Path(path)
        if binary:
            _write_stl_binary(path, self.vertices, self.faces)
        else:
            _write_stl_ascii(path, self.vertices, self.faces)


# ----------------------------------------------------------------------
# Lecture STL (binaire et ASCII), sans dépendance externe
# ----------------------------------------------------------------------
def _read_stl_binary(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    n = struct.unpack_from("<I", data, 80)[0]
    expected = 84 + 50 * n
    if len(data) < expected:
        raise ValueError("Fichier STL binaire tronqué")
    rec = np.frombuffer(data, dtype=np.dtype([
        ("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2"),
    ]), count=n, offset=84)
    verts = rec["v"].reshape(-1, 3).astype(float)
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    return verts, faces


def _read_stl_ascii(text: str) -> tuple[np.ndarray, np.ndarray]:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0] == "vertex":
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not verts:
        raise ValueError("Fichier STL ASCII sans sommets")
    v = np.asarray(verts)
    key = {tuple(np.round(p, 9)): i for i, p in enumerate(v)}
    unique = np.asarray(list(key.keys()))
    faces = np.asarray([key[tuple(np.round(p, 9))] for p in v]).reshape(-1, 3)
    return unique, faces


def load_stl(path: str | Path) -> Mesh:
    path = Path(path)
    data = path.read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:512].lower():
        verts, faces = _read_stl_ascii(data.decode("utf-8", errors="ignore"))
    else:
        verts, faces = _read_stl_binary(data)
    return Mesh(verts, faces, {"source": str(path)})


def _write_stl_binary(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    n = len(faces)
    header = b"hullflow binary STL".ljust(80, b"\0")
    body = bytearray()
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(normals, axis=1)
    ln[ln == 0] = 1.0
    normals = (normals / ln[:, None]).astype("<f4")
    tri = np.empty(n, dtype=[("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    tri["normal"] = normals
    tri["v"] = np.stack([v0, v1, v2], axis=1).astype("<f4")
    body = tri.tobytes()
    path.write_bytes(header + struct.pack("<I", n) + body)


def _write_stl_ascii(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    lines = ["solid hullflow"]
    for f in faces:
        v0, v1, v2 = vertices[f]
        n = np.cross(v1 - v0, v2 - v0)
        ln = np.linalg.norm(n)
        n = n / ln if ln > 0 else n
        lines.append(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}")
        lines.append("    outer loop")
        for v in (v0, v1, v2):
            lines.append(f"      vertex {v[0]:.6e} {v[1]:.6e} {v[2]:.6e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid hullflow")
    path.write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------
# Lecture STEP / Parasolid via cadquery (optionnel)
# ----------------------------------------------------------------------
def load_cad(path: str | Path, tol: float = 1e-4, angular: float = 0.1) -> Mesh:
    """Importe un fichier STEP ou Parasolid via cadquery/OCP (extra `cad`).

    STEP (.step/.stp) : lecture via cadquery. Parasolid (.x_t/.x_b) : lecture via
    le lecteur Parasolid d'OpenCASCADE (OCP) lorsqu'il est disponible.
    """
    path = Path(path)
    ext = path.suffix.lower()
    try:
        import cadquery as cq
    except ImportError as exc:
        raise ImportError(
            "L'import STEP/Parasolid nécessite cadquery : pip install hullflow[cad]"
        ) from exc

    if ext in STEP_EXTS:
        shape = cq.importers.importStep(str(path)).val()
    elif ext in PARASOLID_EXTS:
        shape = _read_parasolid_ocp(path)
    else:
        raise ValueError(f"Format CAO non supporté : {path}")

    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for p1, p2, p3 in shape.tessellate(tol, angular):
        idx = []
        for p in (p1, p2, p3):
            verts.append([p.x, p.y, p.z])
            idx.append(len(verts) - 1)
        faces.append(idx)
    return Mesh(np.asarray(verts), np.asarray(faces), {"source": str(path)})


def _read_parasolid_ocp(path: Path):
    """Lecture Parasolid via OpenCASCADE (module RWPS des versions récentes)."""
    try:
        from OCP.RWPS import RWPS
        from OCP.IFSelect import IFSelect_ReturnStatus
    except ImportError as exc:
        raise ImportError(
            "La lecture Parasolid (.x_t/.x_b) nécessite un OpenCASCADE récent "
            "(module RWPS) : pip install hullflow[cad], ou convertissez le fichier en STEP."
        ) from exc
    reader = RWPS()
    if reader.ReadFile(str(path)) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise ValueError(f"Échec de la lecture Parasolid : {path}")
    reader.TransferRoots()
    return reader.OneShape()


def load_hull(path: str | Path) -> Mesh:
    """Charge une carène selon l'extension : .stl, .step/.stp, .x_t/.x_b."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in STL_EXTS:
        return load_stl(path)
    if ext in STEP_EXTS or ext in PARASOLID_EXTS:
        return load_cad(path)
    raise ValueError(f"Extension non supportée : {ext} (attendu : .stl, .step, .stp, .x_t, .x_b)")


# ----------------------------------------------------------------------
# Carène analytique de Wigley (cas de validation classique)
# ----------------------------------------------------------------------
def wigley_hull(length: float = 100.0, beam: float = 10.0, draft: float = 6.6667,
                nx: int = 41, nz: int = 9, with_bottom: bool = True) -> Mesh:
    """Carène parabolique de Wigley : y = (B/2)(1-(2x/L)^2)(1-(z/T)^2).

    Demi-carène (y >= 0) générée puis symétrisée ; la ligne de flottaison est z = 0
    et le fond de carène z = -T. Utilisée pour la validation du code.
    """
    xs = np.linspace(-length / 2, length / 2, nx)
    zs = np.linspace(-draft, 0.0, nz)
    verts: list[list[float]] = []
    faces: list[list[int]] = []

    def half(sign: int) -> np.ndarray:
        pts = []
        for z in zs:
            for x in xs:
                y = sign * 0.5 * beam * (1 - (2 * x / length) ** 2) * (1 - (z / draft) ** 2)
                pts.append([x, y, z])
        return np.asarray(pts)

    right = half(1)
    left = half(-1)
    verts_np = np.vstack([right, left])
    nr = len(right)

    def idx(side: int, iz: int, ix: int) -> int:
        return side * nr + iz * nx + ix

    for iz in range(nz - 1):
        for ix in range(nx - 1):
            a, b = idx(0, iz, ix), idx(0, iz, ix + 1)
            c, d = idx(0, iz + 1, ix + 1), idx(0, iz + 1, ix)
            faces.append([a, b, c])
            faces.append([a, c, d])
            a, b = idx(1, iz, ix), idx(1, iz, ix + 1)
            c, d = idx(1, iz + 1, ix + 1), idx(1, iz + 1, ix)
            faces.append([a, c, b])
            faces.append([a, d, c])
    if with_bottom:
        zb = -draft
        for ix in range(nx - 1):
            y0 = 0.5 * beam * (1 - (2 * xs[ix] / length) ** 2)
            y1 = 0.5 * beam * (1 - (2 * xs[ix + 1] / length) ** 2)
            base = len(verts_np)
            verts_np = np.vstack([
                verts_np,
                [xs[ix], -y0, zb], [xs[ix], y0, zb],
                [xs[ix + 1], -y1, zb], [xs[ix + 1], y1, zb],
            ])
            faces.append([base, base + 1, base + 3])
            faces.append([base, base + 3, base + 2])
    return Mesh(verts_np, np.asarray(faces, dtype=np.int64), {"source": "wigley"}).orient_outward()
