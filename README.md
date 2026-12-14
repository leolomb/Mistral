# hullflow

Code d'**écoulement potentiel à surface libre** pour calculer la **traînée (résistance) d'une carène de bateau**, dans l'esprit du logiciel ICARE, avec génération/import de maillage à partir d'une carène en **STL**, **STEP** ou **Parasolid**.

## Principe physique

Méthode de **panneaux de Rankine** (sources de potentiel `1/(4πR)` à densité constante) :

- **Carène** : panneaux triangulaires (issus directement du maillage importé) sur la partie mouillée, avec condition de Neumann exacte `∂Φ/∂n = 0` (terme propre `-1/2`) ;
- **Surface libre** : maillage structuré de panneaux rectangulaires en `z = 0`, avec la condition de Kelvin linéarisée `k0·∂φ/∂z + ∂²φ/∂x² = 0` (`k0 = g/U²`), la dérivée seconde en `x` étant évaluée par différences finies sur la grille ;
- **Résistance de vague** `Rw` par intégration de la pression linéaire sur la carène ; **frottement** `Rf` par la corrélation **ITTC-1957** ; résistance totale `Rt = Rw + (1+k)·Rf`.

Conventions : **`x` vers l'amont** (la proue est en `x > 0`, le navire avance vers +x, le sillage s'étend vers les x décroissants), **`y` vers bâbord**, **`z` vers le haut**, surface libre au repos `z = 0`, carène sous `z = 0` ; dans le référentiel du navire, l'écoulement uniforme est selon `-x`.

## Installation

```bash
pip install -e .            # noyau (numpy, scipy)
pip install -e .[cad]       # + import STEP/Parasolid (cadquery / OpenCASCADE)
pip install -e .[test]      # + pytest
```

## Utilisation

```bash
# 1. Générer une carène de test (Wigley) ou importer la vôtre
python -m hullflow.cli wigley --length 100 --beam 10 --draft 6.6667 --out ma_carene.stl

# 2. Informations sur un maillage
python -m hullflow.cli info ma_carene.stl

# 3. Calcul de la résistance à une ou plusieurs vitesses
python -m hullflow.cli run ma_carene.stl --froude 0.25 0.3 0.4 0.5 --nx-fs 100 --ny-fs 26 --out resultats/
# ou vitesse imposée :  run carene.step --speed 9.4 --out resultats/
```

Sorties dans le dossier `--out` : `resistance.csv`, `summary.json`, un fichier
`resultats_FnXXX.vtk` par vitesse (visualisable dans ParaView : `Cp` sur la carène,
`eta` élévation de vague sur la surface libre), et avec `--plot` (extra
`pip install hullflow[plot]`) un **`surface_libre_FnXXX.png`** : carte des contours
de `eta` vue de dessus + coupe longitudinale du sillage.

## Utilisation comme bibliothèque

```python
from hullflow import load_hull, solve, make_free_surface, total_resistance

mesh = load_hull("ma_carene.stl")          # .stl / .step / .x_t
mesh = mesh.merged().orient_outward()      # nettoyage + normales sortantes
fs = make_free_surface(mesh, nx=100, ny=26)
sol = solve(mesh, speed=9.4, fs=fs)        # U en m/s
res = total_resistance(sol)
print(res.wave, res.friction, res.total)   # Rw, Rf, Rt en N
print(sol.free_surface_elevation())        # champ de vague eta
```

## Import de carène

| Format | Extension | Dépendance |
|---|---|---|
| STL (binaire/ASCII) | `.stl` | aucune (lecteur interne) |
| STEP | `.step`, `.stp` | `pip install hullflow[cad]` (cadquery) |
| Parasolid | `.x_t`, `.x_b` | OpenCASCADE récent (module RWPS) via `hullflow[cad]` |

Le maillage importé est nettoyé (fusion des sommets, suppression des faces
dégénérées/doublons), orienté (normales sortantes), et seule la partie mouillée
(sous `z = 0`) est utilisée. Un remaillage par subdivision est disponible :
`mesh.subdivide(levels=1)`.

## Validation et limites

- Sphère immergée : `Cp ≈ 1` au point d'arrêt avant, résistance de vague positive
  et décroissant avec la profondeur (comportement attendu) ;
- Système linéaire bien conditionné, résidu vérifié ;
- La carène de Wigley (`wigley_hull`) sert de cas de validation standard.

Limites : théorie **linéaire** (petits angles de vague, Fn modérés), fluide parfait
pour la partie potentielle (le frottement est ajouté par corrélation ITTC-57),
profondeur infinie, écoulement stationnaire. Pour une validation quantitative
fine de `Cw` sur carène réelle, comparer à l'intégrale de Michell / essais
(à faire : benchmark Wigley complet avec maillage fin).

## Structure

```
src/hullflow/
  geometry.py     # import STL/STEP/Parasolid, nettoyage, maillage, Wigley
  solver.py       # panneaux de Rankine + surface libre (Kelvin linéarisé)
  resistance.py   # Rw (pression) + Rf (ITTC-57) + Rt
  vtkio.py        # export VTK
  cli.py          # interface ligne de commande
tests/            # tests pytest
examples/         # script d'exemple Wigley
```
