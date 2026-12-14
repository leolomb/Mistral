import numpy as np

from hullflow.geometry import Mesh


def icosphere(radius: float, center=(0.0, 0.0, 0.0), nsub: int = 2) -> Mesh:
    t = (1.0 + 5.0**0.5) / 2.0
    verts = np.array(
        [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
         [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    verts /= np.linalg.norm(verts, axis=1)[:, None]
    faces = np.array(
        [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9],
         [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2],
         [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
         [8, 6, 7], [9, 8, 1]])
    v = list(verts)
    for _ in range(nsub):
        mids = {}
        new_faces = []
        for a, b, c in faces:
            def mid(i, j):
                key = (min(i, j), max(i, j))
                if key not in mids:
                    mids[key] = len(v)
                    v.append((v[i] + v[j]) / 2.0)
                return mids[key]
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        faces = np.array(new_faces)
    v = np.asarray(v)
    v = v / np.linalg.norm(v, axis=1)[:, None] * radius + np.asarray(center, float)
    return Mesh(v, faces).merged().orient_outward()
