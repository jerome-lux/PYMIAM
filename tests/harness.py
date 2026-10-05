# -*- coding: utf-8 -*-
"""Non-regression harness for ``local_orientation_field``.

Two things live here, and both are deliberately free of any dependency on
``pymiam`` so that they can be unit tested *today*:

1. :func:`probe_local_orientation_field` -- a **diagnostic** import probe.
   A silent skip is worse than a failure, because it hides a real error behind
   a misleading green run.  This function distinguishes, in one line each:

   * ``package_unimportable`` -- ``import pymiam`` itself fails (e.g. a missing
     optional dependency reached through ``pymiam/__init__.py``);
   * ``submodule_missing``      -- the package imports but none of the candidate
     module paths exist (the module has not been created/moved yet);
   * ``symbol_missing``         -- the module exists but does not export
     ``local_orientation_field``;
   * ``ok``                     -- all good.

   Each status carries the deepest ``pymiam`` frame of the traceback, so the
   skip message names the file and line that has to be fixed.

2. The comparison primitives.  The comparison rule is **not negotiable**:

   * scalars are compared element by element (``rtol=1e-5`` plus an ``atol``
     proportional to the field scale -- the goldens are float32, ~7 significant
     digits, so 1e-9 is unreachable);
   * vectors are compared by **absolute per-voxel correlation**
     ``|v_calc . v_golden| / (|v_calc| |v_golden|)``.

   Comparing x/y/z component by component is **forbidden**: ``np.linalg.eig``
   does not fix the sign of an eigenvector, so a perfectly faithful port
   produces a ``VEC-R2`` with globally flipped signs and would be reported as
   broken.  ``test_sign_flip_is_tolerated_but_componentwise_allclose_is_not``
   in ``test_harness_mechanics.py`` demonstrates exactly that trap.

   Comparisons are always restricted to ``img > 0``.  The background is zero on
   both sides, which is trivially true and masks everything.
"""

from __future__ import division

import importlib
import os
import sys
import traceback

import numpy as np

__all__ = [
    "CANDIDATE_MODULE_PATHS",
    "DEFAULT_IMPL_MODULE_PATH",
    "ImportStatus",
    "probe_local_orientation_field",
    "object_mask",
    "absolute_cosine",
    "AbsoluteCosineResult",
    "compare_scalars",
    "compare_vectors",
    "compare_field",
    "ScalarComparison",
    "VectorComparison",
    "FieldComparison",
    "RTOL",
    "GOLDEN_ATOL_FRACTION",
    "DEFAULT_MIN_COS",
]


# --------------------------------------------------------------------------
# frozen contract
# --------------------------------------------------------------------------

#: Path of the frozen API contract.  The single place the module is looked for.
DEFAULT_IMPL_MODULE_PATH = "pymiam.local_orientations"

#: Every module path that may hold the implementation.  Only the contract path
#: exists: the module has been moved out of its former location and the archive
#: that remains does not carry it, so listing the old path would make the probe
#: report a second, permanently missing candidate.
CANDIDATE_MODULE_PATHS = (
    "pymiam.local_orientations",
)

#: relative tolerance for scalars.  The goldens are float32 on disk.
RTOL = 1e-5

#: absolute tolerance for scalars, as a fraction of the field's own scale.
GOLDEN_ATOL_FRACTION = 1e-6

#: default per-voxel ``|cos|`` floor for the vector field.  ``arccos(0.99)``
#: = 8.1 deg: this is the *angular resolution* of the screen, chosen so that
#: the sign of an eigenvector (indeterminate, see ``docs/API.md`` §6) and the
#: 1-ulp jitter of the ray marching can never make a faithful port look broken.
DEFAULT_MIN_COS = 0.99


# --------------------------------------------------------------------------
# diagnostic import probe
# --------------------------------------------------------------------------


class ImportStatus(object):
    """Outcome of :func:`probe_local_orientation_field`."""

    __slots__ = ("state", "module_path", "function", "reason", "exc_type",
                 "exc_msg", "frame", "tried")

    def __init__(self, state, reason, module_path=None, function=None,
                 exc_type=None, exc_msg=None, frame=None, tried=()):
        self.state = state
        self.reason = reason
        self.module_path = module_path
        self.function = function
        self.exc_type = exc_type
        self.exc_msg = exc_msg
        self.frame = frame
        self.tried = tuple(tried)

    @property
    def ok(self):
        return self.state == "ok"

    def skip_reason(self):
        """One self-contained line, safe to print in a pytest skip message."""
        return "%s: %s" % (self.state, self.reason)

    def __repr__(self):  # pragma: no cover - debugging aid
        return "ImportStatus(state=%r, module_path=%r, reason=%r)" % (
            self.state, self.module_path, self.reason
        )


def _deepest_pymiam_frame(exc):
    """Return ``pymiam/<rel path>:<line>`` for the deepest pymiam frame."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__)
              if "pymiam" in f.filename.replace("\\", "/")]
    if not frames:
        return None
    last = frames[-1]
    norm = last.filename.replace("\\", "/")
    for marker in ("/PYMIAM/", "/pymiam/"):
        if marker in norm:
            norm = norm.split(marker, 1)[1]
            break
    return "pymiam/%s:%d (%s)" % (norm, last.lineno, last.name)


def _root_on_path():
    """Make sure the repository root is importable (pytest usually does it)."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    if root not in sys.path:
        sys.path.insert(0, root)


def probe_local_orientation_field():
    """Locate ``local_orientation_field`` and explain precisely what is missing.

    Never raises: every failure mode is turned into an :class:`ImportStatus`.
    """
    _root_on_path()

    # ---- 1. the package itself ------------------------------------------
    try:
        pkg = importlib.import_module("pymiam")
    except BaseException as exc:  # noqa: BLE001 - we want to report anything
        return ImportStatus(
            state="package_unimportable",
            reason=("the `pymiam` package itself does not import (%s: %s%s) -- "
                    "this is a package import problem, not a "
                    "local_orientations port problem"
                    % (type(exc).__name__, exc,
                       (" -> " + _deepest_pymiam_frame(exc)) if _deepest_pymiam_frame(exc) else "")),
            exc_type=type(exc).__name__,
            exc_msg=str(exc),
            frame=_deepest_pymiam_frame(exc),
        )

    # ---- 2. the sub-module ----------------------------------------------
    seen = []
    for path in CANDIDATE_MODULE_PATHS:
        seen.append(path)
        try:
            mod = importlib.import_module(path)
        except ModuleNotFoundError as exc:
            if exc.name and path.split(".")[-1] not in str(exc.name):
                # a *dependency* of the sub-module is missing, not the module
                return ImportStatus(
                    state="submodule_broken",
                    reason=("`%s` imports but one of its dependencies is "
                            "missing (%s: %s)"
                            % (path, type(exc).__name__, exc)),
                    module_path=path, exc_type=type(exc).__name__,
                    exc_msg=str(exc), frame=_deepest_pymiam_frame(exc), tried=seen,
                )
            continue
        except BaseException as exc:  # noqa: BLE001
            return ImportStatus(
                state="submodule_broken",
                reason=("`%s` raises %s: %s%s"
                        % (path, type(exc).__name__, exc,
                           (" -> " + _deepest_pymiam_frame(exc)) if _deepest_pymiam_frame(exc) else "")),
                module_path=path, exc_type=type(exc).__name__,
                exc_msg=str(exc), frame=_deepest_pymiam_frame(exc), tried=seen,
            )

        fn = getattr(mod, "local_orientation_field", None)
        if fn is None:
            return ImportStatus(
                state="symbol_missing",
                reason=("`%s` imports but does not export "
                        "`local_orientation_field` (public names: %s)"
                        % (path, sorted(n for n in vars(mod) if not n.startswith("_"))[:12])),
                module_path=path, tried=seen,
            )
        return ImportStatus(
            state="ok",
            reason="`%s` expose local_orientation_field" % path,
            module_path=path, function=fn, tried=seen,
        )

    return ImportStatus(
        state="submodule_missing",
        reason=("the `pymiam` package imports but the sub-module does not exist "
                "among %s (it has not been ported / moved yet)"
                % (", ".join(repr(p) for p in seen),)),
        tried=seen,
    )


def require_local_orientation_field(pytest_module=None):
    """Return the callable, or skip the test with a **one-line** reason.

    Parameters
    ----------
    pytest_module : module, optional
        The ``pytest`` module, injected by the caller so that this module stays
        importable (and unit-testable) without pytest.
    """
    status = probe_local_orientation_field()
    if status.ok:
        return status

    reason = status.skip_reason()
    if pytest_module is None:  # pragma: no cover - outside pytest
        raise RuntimeError(reason)
    pytest_module.skip(reason, allow_module_level=True)
    raise AssertionError("unreachable")  # pragma: no cover


# --------------------------------------------------------------------------
# comparison primitives
# --------------------------------------------------------------------------


def object_mask(img):
    """The object voxels -- the only ones that carry information."""
    return np.asarray(img) > 0


def _stack(x, y, z):
    arr = np.stack([np.asarray(x, dtype=np.float64),
                    np.asarray(y, dtype=np.float64),
                    np.asarray(z, dtype=np.float64)])
    return arr


class AbsoluteCosineResult(object):
    """What :func:`absolute_cosine` measured, with the two exclusions separated."""

    __slots__ = ("cos", "skipped", "outside_mask")

    def __init__(self, cos, skipped, outside_mask):
        self.cos = cos
        #: voxels **inside** the mask where one of the two vectors is null:
        #: no direction to compare, so they are not scored
        self.skipped = skipped
        #: voxels outside the mask (background), never scored
        self.outside_mask = outside_mask

    def __iter__(self):
        # backwards-compatible 2-tuple unpacking: cos, skipped
        return iter((self.cos, self.skipped))

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return (self.cos, self.skipped)[i]

    def __repr__(self):  # pragma: no cover
        return ("AbsoluteCosineResult(n=%d, skipped=%d, outside_mask=%d)"
                % (self.cos.size, self.skipped, self.outside_mask))


def absolute_cosine(a, b, mask=None):
    """Per-voxel ``|cos|`` between two vector fields, sign invariant.

    Parameters
    ----------
    a, b : array_like
        Either ``(3, nx, ny, nz)`` or a 4-tuple ``(x, y, z)``.
    mask : array_like of bool, optional
        Voxels to keep.  ``None`` means "everywhere".
    Returns
    -------
    AbsoluteCosineResult
        ``.cos`` is a flat float64 array of ``|cos|``.  ``.skipped`` counts the
        voxels **of the mask** where one of the two vectors is null -- such a
        voxel carries no direction and must not be scored.  ``.outside_mask``
        counts the background voxels, which are excluded on purpose.  The two
        counts are kept apart: conflating them made "5 voxels skipped" look
        like "1453".
        The result also unpacks as the historical ``(cos, skipped)`` pair.
    """
    aa = _stack(*a) if isinstance(a, (tuple, list)) and len(a) == 3 else np.asarray(a, np.float64)
    bb = _stack(*b) if isinstance(b, (tuple, list)) and len(b) == 3 else np.asarray(b, np.float64)
    if aa.shape != bb.shape:
        raise ValueError("vector fields differ in shape: %r vs %r" % (aa.shape, bb.shape))
    if aa.shape[0] != 3:
        raise ValueError("expected a (3, nx, ny, nz) vector field, got %r" % (aa.shape,))

    na = np.sqrt((aa * aa).sum(axis=0))
    nb = np.sqrt((bb * bb).sum(axis=0))
    both_nonzero = (na > 0) & (nb > 0)
    if mask is None:
        inmask = np.ones(aa.shape[1:], dtype=bool)
    else:
        inmask = np.asarray(mask, dtype=bool)
        if inmask.shape != aa.shape[1:]:
            raise ValueError("mask shape %r does not match the field %r"
                             % (inmask.shape, aa.shape[1:]))
    usable = inmask & both_nonzero
    dot = np.abs((aa * bb).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.where(usable, dot / np.maximum(na * nb, 1e-300), np.nan)
    return AbsoluteCosineResult(cos[usable],
                                int(np.count_nonzero(inmask & ~both_nonzero)),
                                int(np.count_nonzero(~inmask)))


class ScalarComparison(object):
    __slots__ = ("ok", "n", "max_abs", "max_rel", "n_bad", "worst", "atol", "rtol",
                 "scale", "worst_index", "n_nonzero_expected", "max_rel_index")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    def __repr__(self):  # pragma: no cover
        return ("ScalarComparison(ok=%s, n=%d, max_abs=%.3e, max_rel=%.3e, "
                "n_bad=%d, worst=%s)" % (self.ok, self.n, self.max_abs,
                                         self.max_rel, self.n_bad, self.worst))


class VectorComparison(object):
    __slots__ = ("ok", "n", "min_cos", "mean_cos", "p01_cos", "n_bad", "skipped",
                 "outside_mask", "min_threshold", "worst")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    def __repr__(self):  # pragma: no cover
        return ("VectorComparison(ok=%s, n=%d, min_cos=%.9f, mean_cos=%.9f, "
                "n_bad=%d, skipped=%d, outside_mask=%d)"
                % (self.ok, self.n, self.min_cos, self.mean_cos, self.n_bad,
                   self.skipped, self.outside_mask))


class FieldComparison(object):
    __slots__ = ("ok", "scalar", "vector", "n_voxels")

    def __init__(self, scalar, vector, n_voxels):
        self.scalar = scalar
        self.vector = vector
        self.n_voxels = n_voxels
        self.ok = bool(scalar.ok and vector.ok)

    def summary(self):
        return ("scalars: %r | vectors: %r" % (self.scalar, self.vector))

    def __repr__(self):  # pragma: no cover
        return "FieldComparison(ok=%s, %s)" % (self.ok, self.summary())


def compare_scalars(actual, expected, mask=None, rtol=RTOL, atol=None,
                    atol_fraction=GOLDEN_ATOL_FRACTION):
    """Element-by-element comparison of a scalar field over ``mask``.

    ``atol`` defaults to ``atol_fraction * max|expected|`` over the compared
    voxels, which is what a float32 golden can support.
    """
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    if a.shape != e.shape:
        raise ValueError("scalar fields differ in shape: %r vs %r" % (a.shape, e.shape))
    if mask is None:
        mask = np.ones(a.shape, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("empty comparison mask")

    av = a[mask]
    ev = e[mask]
    diff = np.abs(av - ev)
    scale = float(np.abs(ev).max()) if ev.size else 0.0
    if atol is None:
        atol = atol_fraction * scale
    tol = atol + rtol * np.abs(ev)
    bad = diff > tol
    # ``max_rel`` is only meaningful where the expected value is non-null.
    # Dividing by ``1e-300`` at a voxel where the golden is exactly 0 (the
    # golden has one such voxel, and any field produced by a different code
    # path will have some) yields 7.5e+300, which buries the number the caller
    # actually needs.
    nz = ev != 0
    if nz.any():
        rel = diff[nz] / np.abs(ev[nz])
        max_rel = float(rel.max())
        worst_rel_i = int(np.argmax(rel))
    else:  # pragma: no cover - degenerate
        rel = np.zeros_like(diff)
        max_rel = 0.0
        worst_rel_i = 0
    worst_i = int(np.argmax(diff)) if diff.size else -1
    return ScalarComparison(
        ok=not bool(bad.any()),
        n=int(av.size),
        max_abs=float(diff.max()) if diff.size else 0.0,
        max_rel=max_rel,
        n_bad=int(bad.sum()),
        worst=float(av[worst_i]) if worst_i >= 0 else None,
        atol=float(atol),
        rtol=float(rtol),
        scale=scale,
        worst_index=worst_i,
        n_nonzero_expected=int(nz.sum()),
        max_rel_index=worst_rel_i,
    )


def compare_vectors(actual, expected, mask=None, min_cos=DEFAULT_MIN_COS):
    """Sign-invariant per-voxel comparison by absolute cosine.

    ``min_cos`` is applied to **every** compared voxel.  The default 0.99 is an
    *angular resolution* of ``arccos(0.99) = 8.1 deg``: a rotation smaller than
    that is a real drift that this screen deliberately does not resolve.  Use a
    lower value for a stricter check.
    """
    res = absolute_cosine(actual, expected, mask)
    cos = res.cos
    if cos.size == 0:
        raise ValueError("empty comparison mask / no voxel with two non-null vectors")
    bad = cos < min_cos
    worst_i = int(np.argmin(cos))
    return VectorComparison(
        ok=not bool(bad.any()),
        n=int(cos.size),
        min_cos=float(cos.min()),
        mean_cos=float(cos.mean()),
        p01_cos=float(np.percentile(cos, 1)),
        n_bad=int(bad.sum()),
        skipped=int(res.skipped),
        outside_mask=int(res.outside_mask),
        min_threshold=float(min_cos),
        worst=float(cos[worst_i]),
    )


def compare_field(x, y, z, scalars, golden_vec, golden_scalar, mask=None,
                  rtol=RTOL, atol=None, min_cos=DEFAULT_MIN_COS,
                  atol_fraction=GOLDEN_ATOL_FRACTION):
    """Compare a whole ``local_orientation_field`` result against a golden.

    ``golden_vec`` is ``(3, nx, ny, nz)`` or a ``(gx, gy, gz)`` 3-tuple.
    Scalars are compared element by element, vectors by absolute cosine.
    """
    mask = object_mask_from_any(mask, x, y, z, scalars)
    n = int(np.count_nonzero(mask))
    sc = compare_scalars(scalars, golden_scalar, mask, rtol=rtol, atol=atol,
                         atol_fraction=atol_fraction)
    vc = compare_vectors((x, y, z), golden_vec, mask, min_cos=min_cos)
    return FieldComparison(sc, vc, n)


def object_mask_from_any(mask, *fields):
    if mask is not None:
        return np.asarray(mask, dtype=bool)
    ref = np.asarray(fields[0])
    return np.ones(ref.shape, dtype=bool)