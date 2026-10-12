"""pymiam -- analysis of porous medium images.

    Aggregation of the submodules. Each `import *` is guarded: a
    missing optional dependency (cupy, vtk, pyvista, PIL, ...) must
    not prevent the rest of the package from importing. The optional
    dependencies are imported inside the functions that use them or
    under an import guard at module level (see
    `pymiam.analysis._import_cupy`, `pymiam.io`), so this guard only
    masks real import errors, and emits an explicit `RuntimeWarning`.

    Core required dependencies: numpy, scipy, scikit-image, h5py, numba.
"""
import importlib
import warnings

_SUBMODULES = ("io", "ops", "filters", "vizu", "utils", "analysis")

for _name in _SUBMODULES:
    try:
        _module = importlib.import_module("pymiam." + _name)
    except ImportError as _exc:  # pragma: no cover - depends on the environment
        warnings.warn(
            "pymiam.%s could not be imported (%s); its functions are "
            "not available in pymiam." % (_name, _exc),
            RuntimeWarning,
            stacklevel=2,
        )
        continue

    # Reproduces the semantics of `from pymiam.<name> import *`.
    if hasattr(_module, "__all__"):
        _exported = list(_module.__all__)
    else:
        _exported = [n for n in dir(_module) if not n.startswith("_")]
    for _export in _exported:
        globals()[_export] = getattr(_module, _export)

del _name, _module, _exported, _export