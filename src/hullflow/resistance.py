"""Résistance totale d'une carène : résistance de vague + frottement visqueux.

- Rw : fournie par le solveur (intégration de la pression sur la carène) ;
- Rf : frottement de peau selon la corrélation ITTC-1957,
      Cf = 0.075 / (log10(Re) - 2)^2,  Re = U L / nu ;
- Rt = Rw + (1 + k) Rf  (facteur de forme k optionnel).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RHO_SEAWATER = 1025.0
NU_SEAWATER = 1.19e-6  # m^2/s à ~15 °C


@dataclass
class Resistance:
    speed: float
    froude: float
    wave: float          # Rw [N]
    friction: float      # Rf [N]
    total: float         # Rt [N]
    cf: float            # coefficient de frottement ITTC
    reynolds: float
    wetted_area: float
    length: float

    def coefficients(self, rho: float) -> dict:
        q = 0.5 * rho * self.speed**2
        return {
            "Cw": self.wave / (q * self.wetted_area),
            "Cf": self.cf,
            "Ct": self.total / (q * self.wetted_area),
        }


def ittc57_cf(reynolds: float) -> float:
    if reynolds <= 0:
        raise ValueError("Reynolds doit être positif")
    return 0.075 / (np.log10(reynolds) - 2.0) ** 2


def friction_resistance(speed: float, wetted_area: float, length: float,
                        rho: float = RHO_SEAWATER, nu: float = NU_SEAWATER,
                        form_factor: float = 0.0) -> tuple[float, float, float]:
    """Renvoie (Rf, Cf, Re)."""
    re = speed * length / nu
    cf = ittc57_cf(re)
    rf = (1.0 + form_factor) * 0.5 * rho * speed**2 * wetted_area * cf
    return rf, cf, re


def total_resistance(sol, rho: float = RHO_SEAWATER, nu: float = NU_SEAWATER,
                     form_factor: float = 0.0, length: float | None = None) -> Resistance:
    """Résistance totale à partir d'une Solution du solveur."""
    hull = sol.hull
    lo, hi = hull.bounds()
    L = float(hi[0] - lo[0]) if length is None else float(length)
    S = hull.surface_area()
    Rw = sol.wave_resistance()
    Rf, cf, re = friction_resistance(sol.speed, S, L, rho=rho, nu=nu, form_factor=form_factor)
    return Resistance(
        speed=sol.speed, froude=sol.speed / np.sqrt(sol.g * L),
        wave=Rw, friction=Rf, total=Rw + Rf,
        cf=cf, reynolds=re, wetted_area=S, length=L,
    )
