"""pymiam -- analyse d'images de milieu poreux.

Agregation des sous-modules. Chaque `import *` est sous garde-faux : une
dependance optionnelle absente (cupy, vtk, mayavi, SimpleITK, tvtk, PIL...)
ne doit pas empecher le reste du package de s'importer. Les dependances
optionnelles sont importees a l'interieur des fonctions qui les utilisent
(cf. `pymiam.analysis._import_cupy`, `pymiam.io`, `pymiam.filters`), donc ce
garde-faux ne masque que les erreurs d'import reelles, et emet un
`RuntimeWarning` explicite.
"""
import importlib
import warnings

_SUBMODULES = ("io", "filters", "vizu", "utils", "analysis")

for _name in _SUBMODULES:
    try:
        _module = importlib.import_module("pymiam." + _name)
    except ImportError as _exc:  # pragma: no cover - depend de l'environnement
        warnings.warn(
            "pymiam.%s n'a pas pu etre importe (%s) ; ses fonctions ne sont "
            "pas disponibles dans pymiam." % (_name, _exc),
            RuntimeWarning,
            stacklevel=2,
        )
        continue

    # Reproduit la semantique de `from pymiam.<nom> import *`.
    if hasattr(_module, "__all__"):
        _exported = list(_module.__all__)
    else:
        _exported = [n for n in dir(_module) if not n.startswith("_")]
    for _export in _exported:
        globals()[_export] = getattr(_module, _export)

del _name, _module, _exported, _export