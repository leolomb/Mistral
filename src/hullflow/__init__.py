"""hullflow : écoulement potentiel à surface libre pour la résistance de carène.

Méthode de panneaux de Rankine sur la carène et sur un maillage de la surface
libre (condition de Kelvin linéarisée), avec génération/import de maillage
(STL, STEP, Parasolid) et calcul de la résistance de vague + frottement ITTC-57.
"""

from .geometry import Mesh, load_hull, load_stl, load_cad, wigley_hull
from .solver import Solution, FreeSurface, solve, make_free_surface
from .resistance import Resistance, total_resistance, friction_resistance, ittc57_cf

__version__ = "0.1.0"

__all__ = [
    "Mesh", "load_hull", "load_stl", "load_cad", "wigley_hull",
    "Solution", "FreeSurface", "solve", "make_free_surface",
    "Resistance", "total_resistance", "friction_resistance", "ittc57_cf",
    "__version__",
]
