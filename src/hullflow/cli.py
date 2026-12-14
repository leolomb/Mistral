"""Interface en ligne de commande hullflow.

Exemples :
  hullflow info carene.stl
  hullflow wigley --length 100 --beam 10 --draft 6.6667 --out wigley.stl
  hullflow run carene.stl --speed 9.4 --nx-fs 100 --ny-fs 26 --out resultats/
  hullflow run carene.stl --froude 0.3 0.4 0.5 --out resultats/
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .geometry import load_hull, wigley_hull
from .resistance import total_resistance
from .solver import make_free_surface, solve
from .vtkio import write_solution_vtk


def _cmd_info(args) -> int:
    mesh = load_hull(args.file)
    mesh = mesh.merged().orient_outward()
    stats = mesh.stats()
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_wigley(args) -> int:
    mesh = wigley_hull(args.length, args.beam, args.draft, nx=args.nx, nz=args.nz)
    mesh = mesh.merged().orient_outward()
    out = Path(args.out)
    mesh.write_stl(out, binary=not args.ascii)
    print(f"Carène de Wigley écrite dans {out} "
          f"({len(mesh.faces)} faces, volume {mesh.signed_volume():.1f} m^3)")
    return 0


def _cmd_run(args) -> int:
    mesh = load_hull(args.file).merged().orient_outward()
    lo, hi = mesh.bounds()
    L = float(hi[0] - lo[0])
    g = 9.81
    if args.froude:
        speeds = [fn * np.sqrt(g * L) for fn in args.froude]
    else:
        speeds = [args.speed]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for U in speeds:
        fs = make_free_surface(mesh, nx=args.nx_fs, ny=args.ny_fs,
                               x_upstream=args.x_upstream, x_downstream=args.x_downstream,
                               y_half=args.y_half)
        sol = solve(mesh, U, fs=fs, rho=args.rho)
        res = total_resistance(sol, rho=args.rho, nu=args.nu,
                               form_factor=args.form_factor, length=L)
        tag = f"Fn{res.froude:.3f}"
        write_solution_vtk(sol, out / f"resultats_{tag}.vtk")
        if args.plot:
            from .plotting import plot_free_surface
            plot_free_surface(sol, out / f"surface_libre_{tag}.png",
                              title=f"Surface libre — Fn={res.froude:.3f}, U={res.speed:.2f} m/s")
        coeffs = res.coefficients(args.rho)
        row = {
            "speed_m_s": res.speed, "froude": res.froude,
            "Re": res.reynolds, "Rw_N": res.wave, "Rf_N": res.friction,
            "Rt_N": res.total, "Cw": coeffs["Cw"], "Cf": coeffs["Cf"], "Ct": coeffs["Ct"],
        }
        rows.append(row)
        print(f"U={res.speed:6.2f} m/s (Fn={res.froude:.3f}) : "
              f"Rw={res.wave:10.1f} N, Rf={res.friction:10.1f} N, Rt={res.total:10.1f} N, "
              f"Cw={coeffs['Cw']:.3e}, Ct={coeffs['Ct']:.3e}")
    with open(out / "resistance.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(out / "summary.json", "w") as f:
        json.dump({"hull": str(args.file), "length": L,
                   "wetted_area": res.wetted_area, "results": rows}, f, indent=2)
    print(f"Résultats écrits dans {out}/ (resistance.csv, summary.json, *.vtk)")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="hullflow", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="informations sur un maillage de carène")
    p_info.add_argument("file")
    p_info.set_defaults(func=_cmd_info)

    p_wig = sub.add_parser("wigley", help="génère une carène de Wigley (STL)")
    p_wig.add_argument("--length", type=float, default=100.0)
    p_wig.add_argument("--beam", type=float, default=10.0)
    p_wig.add_argument("--draft", type=float, default=6.6667)
    p_wig.add_argument("--nx", type=int, default=41)
    p_wig.add_argument("--nz", type=int, default=9)
    p_wig.add_argument("--out", default="wigley.stl")
    p_wig.add_argument("--ascii", action="store_true")
    p_wig.set_defaults(func=_cmd_wigley)

    p_run = sub.add_parser("run", help="calcule la résistance d'une carène")
    p_run.add_argument("file", help="carène (.stl, .step/.stp, .x_t/.x_b)")
    p_run.add_argument("--speed", type=float, nargs="+", default=[5.0], help="vitesse(s) [m/s]")
    p_run.add_argument("--froude", type=float, nargs="+", default=None, help="nombre(s) de Froude")
    p_run.add_argument("--nx-fs", type=int, default=60)
    p_run.add_argument("--ny-fs", type=int, default=20)
    p_run.add_argument("--x-upstream", type=float, default=None)
    p_run.add_argument("--x-downstream", type=float, default=None)
    p_run.add_argument("--y-half", type=float, default=None)
    p_run.add_argument("--rho", type=float, default=1025.0)
    p_run.add_argument("--nu", type=float, default=1.19e-6)
    p_run.add_argument("--form-factor", type=float, default=0.0)
    p_run.add_argument("--plot", action="store_true",
                       help="exporte aussi un PNG de la surface libre (nécessite matplotlib)")
    p_run.add_argument("--out", default="resultats")
    p_run.set_defaults(func=_cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
