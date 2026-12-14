"""Exemple : résistance de vague de la carène de Wigley sur une plage de Froude.

Lancer :  python examples/run_wigley.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from hullflow import make_free_surface, solve, total_resistance, wigley_hull
from hullflow.vtkio import write_solution_vtk


def main() -> None:
    g = 9.81
    rho = 1025.0
    L, B, T = 100.0, 10.0, 6.6667
    mesh = wigley_hull(L, B, T, nx=31, nz=9).merged().orient_outward()
    print(f"Carène de Wigley L={L} B={B} T={T} : {len(mesh.faces)} panneaux")
    out = Path(__file__).resolve().parent / "sortie"
    out.mkdir(exist_ok=True)
    print(f"{'Fn':>5} {'U [m/s]':>8} {'Rw [N]':>12} {'Rf [N]':>12} {'Rt [N]':>12} {'Cw':>10}")
    for fn in (0.25, 0.3, 0.35, 0.4, 0.5):
        U = fn * np.sqrt(g * L)
        fs = make_free_surface(mesh, nx=120, ny=36, x_downstream=6.0 * L, y_half=2.0 * B)
        sol = solve(mesh, U, fs=fs, rho=rho)
        res = total_resistance(sol, rho=rho, length=L)
        coeffs = res.coefficients(rho)
        write_solution_vtk(sol, out / f"wigley_Fn{fn:.2f}.vtk")
        print(f"{fn:5.2f} {U:8.2f} {res.wave:12.1f} {res.friction:12.1f} "
              f"{res.total:12.1f} {coeffs['Cw']:10.3e}")
    print(f"Fichiers VTK écrits dans {out}")


if __name__ == "__main__":
    main()
