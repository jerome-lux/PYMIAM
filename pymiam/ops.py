# -*- coding: utf-8 -*-
"""pymiam.ops -- core CPU morphological operations.

Dedicated module for the low-level, high-performance CPU primitives used
throughout the package:

    * ``erosion`` / ``dilation`` : Numba-optimized grey-level (and binary)
      erosion and dilation. They accept a footprint (structuring element),
      a boundary ``mode`` and a constant ``cval``, following the default
      parameter logic of ``scipy.ndimage`` (``mode='reflect'``, ``cval=0``).
      They work for both binary and grayscale images and for 2-D / 3-D arrays.

    * ``infrec`` / ``suprec`` : morphological reconstruction by
      dilation (infimum) and by erosion (supremum). These are the CPU
      counterparts moved out of ``pymiam.filters`` and now built on top of
      the Numba ``dilation``/``erosion`` kernels above.

``numba`` is an optional dependency (like in ``pymiam.filters``): if it is
not available, every function transparently falls back to the equivalent
``scipy.ndimage`` routine, so ``import pymiam`` keeps working.
"""

import numpy as np
import scipy.ndimage as nd

# numba is an optional dependency: imported under a guard so that the rest
# of the package (and `import pymiam`) keeps working without it.
try:
    from numba import njit, prange
    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - depends on the environment
    njit = None
    prange = None
    _HAS_NUMBA = False


# ---------------------------------------------------------------------------
# Boundary-mode codes (mirror scipy.ndimage semantics)
# ---------------------------------------------------------------------------
_MODE_REFLECT = 0
_MODE_CONSTANT = 1
_MODE_NEAREST = 2
_MODE_MIRROR = 3
_MODE_WRAP = 4

_MODE_MAP = {
    "reflect": _MODE_REFLECT,
    "constant": _MODE_CONSTANT,
    "nearest": _MODE_NEAREST,
    "mirror": _MODE_MIRROR,
    "wrap": _MODE_WRAP,
}


def _resolve_mode(mode):
    """Translate a scipy.ndimage boundary mode string into an int code."""
    if isinstance(mode, str):
        try:
            return _MODE_MAP[mode]
        except KeyError:
            raise ValueError(
                "Invalid boundary mode %r. Expected one of %s"
                % (mode, sorted(_MODE_MAP))
            )
    return int(mode)


def _as_origin(origin, ndim):
    """Normalize the origin argument to a 1-D int array of length ndim."""
    if origin is None:
        return np.zeros(ndim, dtype=np.int64)
    if np.isscalar(origin):
        return np.full(ndim, int(origin), dtype=np.int64)
    arr = np.asarray(origin, dtype=np.int64).ravel()
    if arr.size != ndim:
        raise ValueError("origin must have %d elements" % ndim)
    return arr


def _make_se(ndim, connectivity):
    """Build a binary structuring element for a given connectivity."""
    if connectivity == "taxicab":
        return nd.generate_binary_structure(ndim, 1)
    # "chessboard" (default) or anything else falls back to the full cube.
    return nd.generate_binary_structure(ndim, ndim)


def _default_footprint(ndim):
    """A rectangular all-ones footprint (scipy.ndimage default shape)."""
    return np.ones((3,) * ndim, dtype=bool)


# ---------------------------------------------------------------------------
# Numba boundary-index mapping
# ---------------------------------------------------------------------------
@njit(cache=True)
def _b_idx(idx, size, mode):
    """Map a possibly out-of-bounds index to a valid one according to ``mode``.

    Returns only the mapped (in-bounds) index as an int. Whether the original
    index fell outside the array (relevant only for ``constant`` mode) is
    checked by the caller, because returning a tuple from a helper called
    inside a Numba ``prange`` loop is known to misbehave.
    """
    if mode == _MODE_NEAREST:
        if idx < 0:
            return 0
        if idx >= size:
            return size - 1
        return idx

    if mode == _MODE_CONSTANT:
        # Clamp into bounds; the caller detects the out-of-bounds case and
        # substitutes ``cval``.
        if idx < 0:
            return 0
        if idx >= size:
            return size - 1
        return idx

    if mode == _MODE_WRAP:
        r = idx % size
        if r < 0:
            r += size
        return r

    if mode == _MODE_REFLECT:
        # scipy 'reflect' (d c b a | a b c d | d c b a | ...) : the boundary
        # value is repeated, giving a period of 2*size.
        if size <= 1:
            return 0
        m = 2 * size
        r = idx % m
        if r < 0:
            r += m
        if r < size:
            return r
        return m - 1 - r

    # _MODE_MIRROR
    # scipy 'mirror' (d c b | a b c d | c b a | ...) : the boundary value is
    # NOT repeated, giving a period of 2*(size-1).
    if size <= 1:
        return 0
    m = 2 * (size - 1)
    r = idx % m
    if r < 0:
        r += m
    if r > size - 1:
        r = m - r
    return r


@njit(cache=True)
def _out_of_bounds(idx, size):
    """True when ``idx`` is outside [0, size) (used only for constant mode)."""
    return idx < 0 or idx >= size


# ---------------------------------------------------------------------------
# Numba kernels : 2-D and 3-D dilation / erosion
# ---------------------------------------------------------------------------
@njit(cache=True, parallel=True, fastmath=True)
def _dilation3d(img, se, mode, cval, origin, init):
    """Grey-level dilation of a 3-D image: local maximum over the footprint.

    Numba kernel, parallel over the first axis (z). ``se`` is the boolean
    footprint, ``mode`` a boundary-mode code (see ``_MODE_*``), ``cval`` the
    fill value used in ``constant`` mode, ``origin`` the per-axis origin
    offset, and ``init`` the neutral starting value (dtype minimum).
    """
    out = np.empty_like(img)
    nz, ny, nx = se.shape
    cz, cy, cx = nz // 2, ny // 2, nx // 2
    sz, sy, sx = img.shape
    const = (mode == _MODE_CONSTANT)
    for z in prange(sz):
        for y in range(sy):
            for x in range(sx):
                mx = init
                for dz in range(nz):
                    iz = z + cz - dz + origin[0]
                    mz = _b_idx(iz, sz, mode)
                    z_oob = const and _out_of_bounds(iz, sz)
                    for dy in range(ny):
                        iy = y + cy - dy + origin[1]
                        my = _b_idx(iy, sy, mode)
                        y_oob = const and _out_of_bounds(iy, sy)
                        for dx in range(nx):
                            if not se[dz, dy, dx]:
                                continue
                            ix = x + cx - dx + origin[2]
                            mxi = _b_idx(ix, sx, mode)
                            if z_oob or y_oob or (const and _out_of_bounds(ix, sx)):
                                v = cval
                            else:
                                v = img[mz, my, mxi]
                            if v > mx:
                                mx = v
                out[z, y, x] = mx
    return out


@njit(cache=True, parallel=True, fastmath=True)
def _erosion3d(img, se, mode, cval, origin, init):
    """Grey-level erosion of a 3-D image: local minimum over the footprint.

    Numba kernel, parallel over the first axis (z). ``se`` is the boolean
    footprint, ``mode`` a boundary-mode code (see ``_MODE_*``), ``cval`` the
    fill value used in ``constant`` mode, ``origin`` the per-axis origin
    offset, and ``init`` the neutral starting value (dtype maximum).
    """
    out = np.empty_like(img)
    nz, ny, nx = se.shape
    cz, cy, cx = nz // 2, ny // 2, nx // 2
    sz, sy, sx = img.shape
    const = (mode == _MODE_CONSTANT)
    for z in prange(sz):
        for y in range(sy):
            for x in range(sx):
                mn = init
                for dz in range(nz):
                    iz = z + dz - cz - origin[0]
                    mz = _b_idx(iz, sz, mode)
                    z_oob = const and _out_of_bounds(iz, sz)
                    for dy in range(ny):
                        iy = y + dy - cy - origin[1]
                        my = _b_idx(iy, sy, mode)
                        y_oob = const and _out_of_bounds(iy, sy)
                        for dx in range(nx):
                            if not se[dz, dy, dx]:
                                continue
                            ix = x + dx - cx - origin[2]
                            mxi = _b_idx(ix, sx, mode)
                            if z_oob or y_oob or (const and _out_of_bounds(ix, sx)):
                                v = cval
                            else:
                                v = img[mz, my, mxi]
                            if v < mn:
                                mn = v
                out[z, y, x] = mn
    return out


@njit(cache=True, parallel=True, fastmath=True)
def _dilation2d(img, se, mode, cval, origin, init):
    """Grey-level dilation of a 2-D image: local maximum over the footprint.

    Numba kernel, parallel over the first axis (y). ``se`` is the boolean
    footprint, ``mode`` a boundary-mode code (see ``_MODE_*``), ``cval`` the
    fill value used in ``constant`` mode, ``origin`` the per-axis origin
    offset, and ``init`` the neutral starting value (dtype minimum).
    """
    out = np.empty_like(img)
    ny, nx = se.shape
    cy, cx = ny // 2, nx // 2
    sy, sx = img.shape
    const = (mode == _MODE_CONSTANT)
    for y in prange(sy):
        for x in range(sx):
            mx = init
            for dy in range(ny):
                iy = y + cy - dy + origin[0]
                my = _b_idx(iy, sy, mode)
                y_oob = const and _out_of_bounds(iy, sy)
                for dx in range(nx):
                    if not se[dy, dx]:
                        continue
                    ix = x + cx - dx + origin[1]
                    mxi = _b_idx(ix, sx, mode)
                    if y_oob or (const and _out_of_bounds(ix, sx)):
                        v = cval
                    else:
                        v = img[my, mxi]
                    if v > mx:
                        mx = v
            out[y, x] = mx
    return out


@njit(cache=True, parallel=True, fastmath=True)
def _erosion2d(img, se, mode, cval, origin, init):
    """Grey-level erosion of a 2-D image: local minimum over the footprint.

    Numba kernel, parallel over the first axis (y). ``se`` is the boolean
    footprint, ``mode`` a boundary-mode code (see ``_MODE_*``), ``cval`` the
    fill value used in ``constant`` mode, ``origin`` the per-axis origin
    offset, and ``init`` the neutral starting value (dtype maximum).
    """
    out = np.empty_like(img)
    ny, nx = se.shape
    cy, cx = ny // 2, nx // 2
    sy, sx = img.shape
    const = (mode == _MODE_CONSTANT)
    for y in prange(sy):
        for x in range(sx):
            mn = init
            for dy in range(ny):
                iy = y + dy - cy - origin[0]
                my = _b_idx(iy, sy, mode)
                y_oob = const and _out_of_bounds(iy, sy)
                for dx in range(nx):
                    if not se[dy, dx]:
                        continue
                    ix = x + dx - cx - origin[1]
                    mxi = _b_idx(ix, sx, mode)
                    if y_oob or (const and _out_of_bounds(ix, sx)):
                        v = cval
                    else:
                        v = img[my, mxi]
                    if v < mn:
                        mn = v
            out[y, x] = mn
    return out


# ---------------------------------------------------------------------------
# Public API : dilation / erosion
# ---------------------------------------------------------------------------
def dilation(input, footprint=None, mode="reflect", cval=0.0, output=None, origin=0):
    """Grey-level dilation (local maximum over a footprint).

    Parameters mirror ``scipy.ndimage`` defaults:
      * ``mode``  : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'},
                    default ``'reflect'``.
      * ``cval``  : value used in ``'constant'`` mode, default ``0.0``.
      * ``origin``: neighborhood placement offset, default ``0``.

    Works for binary and grayscale images, in 2-D and 3-D. Numba-accelerated
    when available, otherwise falls back to ``scipy.ndimage.grey_dilation``.
    """
    input = np.asarray(input)
    ndim = input.ndim
    if footprint is None:
        footprint = _default_footprint(ndim)
    footprint = np.asanyarray(footprint) != 0
    if footprint.ndim != ndim:
        raise ValueError("footprint dimensionality does not match input")

    mode_c = _resolve_mode(mode)
    org = _as_origin(origin, ndim)
    if input.dtype.kind == "f":
        cval = float(cval)
        init = -np.inf
    else:
        cval = input.dtype.type(cval)
        init = input.dtype.type(np.iinfo(input.dtype).min)

    if not _HAS_NUMBA:
        result = nd.grey_dilation(input, footprint=footprint, mode=mode, cval=cval)
        if output is not None:
            np.copyto(output, result)
            return output
        return result

    if ndim == 3:
        result = _dilation3d(input, footprint, mode_c, cval, org, init)
    elif ndim == 2:
        result = _dilation2d(input, footprint, mode_c, cval, org, init)
    else:
        result = nd.grey_dilation(input, footprint=footprint, mode=mode, cval=cval)

    if output is not None:
        np.copyto(output, result)
        return output
    return result


def erosion(input, footprint=None, mode="reflect", cval=0.0, output=None, origin=0):
    """Grey-level erosion (local minimum over a footprint).

    Parameters mirror ``scipy.ndimage`` defaults:
      * ``mode``  : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'},
                    default ``'reflect'``.
      * ``cval``  : value used in ``'constant'`` mode, default ``0.0``.
      * ``origin``: neighborhood placement offset, default ``0``.

    Works for binary and grayscale images, in 2-D and 3-D. Numba-accelerated
    when available, otherwise falls back to ``scipy.ndimage.grey_erosion``.
    """
    input = np.asarray(input)
    ndim = input.ndim
    if footprint is None:
        footprint = _default_footprint(ndim)
    footprint = np.asanyarray(footprint) != 0
    if footprint.ndim != ndim:
        raise ValueError("footprint dimensionality does not match input")

    mode_c = _resolve_mode(mode)
    org = _as_origin(origin, ndim)
    if input.dtype.kind == "f":
        cval = float(cval)
        init = np.inf
    else:
        cval = input.dtype.type(cval)
        init = input.dtype.type(np.iinfo(input.dtype).max)

    if not _HAS_NUMBA:
        result = nd.grey_erosion(input, footprint=footprint, mode=mode, cval=cval)
        if output is not None:
            np.copyto(output, result)
            return output
        return result

    if ndim == 3:
        result = _erosion3d(input, footprint, mode_c, cval, org, init)
    elif ndim == 2:
        result = _erosion2d(input, footprint, mode_c, cval, org, init)
    else:
        result = nd.grey_erosion(input, footprint=footprint, mode=mode, cval=cval)

    if output is not None:
        np.copyto(output, result)
        return output
    return result


# ---------------------------------------------------------------------------
# Public API : morphological reconstruction (infrec / supre...
# ---------------------------------------------------------------------------
def infrec(input, marker, connectivity="chessboard"):
    """Morphological reconstruction by dilation (infimum reconstruction).

    Iterates ``marker <- min(dilation(marker), input)`` until convergence.

    Parameters
    ----------
    input : ndarray
        Conditioning image.
    marker : ndarray
        Marker image (must satisfy ``marker <= input`` for a well-posed
        reconstruction).
    connectivity : str, optional
        ``'chessboard'`` (full neighborhood, default) or ``'taxicab'``
        (face-adjacent neighborhood).

    Returns
    -------
    ndarray
        Reconstructed image.
    """
    se = _make_se(input.ndim, connectivity)
    marker = np.array(marker, copy=True)
    # Iteration cap. For a well-posed reconstruction (marker <= input) the
    # value propagates at most one voxel per iteration, so the L1 diameter
    # of the image is enough. In general (marker not bounded by input) the
    # min-max relaxation needs more sweeps to settle, so the cap is the
    # number of cells minus one -- the Bellman-Ford bound for a relaxation
    # over the n-cell adjacency graph (the map has no cycles on the finite
    # lattice of states, so the cap is only a safety valve and the loop
    # always stops at the true fixed point before reaching it).
    max_iter = int(np.prod(input.shape)) - 1
    for _ in range(max_iter):
        temp = marker
        marker = dilation(marker, footprint=se, mode="reflect", cval=0.0)
        marker = np.minimum(marker, input)
        if np.array_equal(marker, temp):
            break
    return marker

def suprec(input, marker, connectivity="chessboard"):
    """Morphological reconstruction by erosion (supremum reconstruction).

    Iterates ``marker <- max(erosion(marker), input)`` until convergence.

    Parameters
    ----------
    input : ndarray
        Conditioning image.
    marker : ndarray
        Marker image (must satisfy ``marker >= input`` for a well-posed
        reconstruction).
    connectivity : str, optional
        ``'chessboard'`` (full neighborhood, default) or ``'taxicab'``
        (face-adjacent neighborhood).

    Returns
    -------
    ndarray
        Reconstructed image.
    """
    se = _make_se(input.ndim, connectivity)
    marker = np.array(marker, copy=True)
    # Iteration cap: see the matching comment in :func:`infrec` --
    # n - 1 (Bellman-Ford bound), a safety valve above the true
    # convergence point of the relaxation.
    max_iter = int(np.prod(input.shape)) - 1
    for _ in range(max_iter):
        temp = marker
        marker = erosion(marker, footprint=se, mode="reflect", cval=0.0)
        marker = np.maximum(marker, input)
        if np.array_equal(marker, temp):
            break
    return marker


# ---------------------------------------------------------------------------
# Public API : CuPy (GPU) morphological reconstruction
# ---------------------------------------------------------------------------
def infrec_cupy(im, marker, connectivity="chessboard"):
    """Morphological reconstruction by dilation (infimum), CuPy (GPU) version.

    GPU counterpart of :func:`infrec`. Runs on CuPy (``cupyx.scipy.ndimage``)
    and returns a NumPy array. ``cupy`` is imported lazily so that
    ``import pymiam`` keeps working without it installed.

    Parameters
    ----------
    im : ndarray
        Conditioning image (upper bound).
    marker : ndarray
        Marker image (must satisfy ``marker <= im``).
    connectivity : str, optional
        ``'chessboard'`` (default) or ``'taxicab'``.

    Returns
    -------
    ndarray
        Reconstructed image (NumPy).
    """
    import cupy as cp
    from cupyx.scipy.ndimage import (
        maximum_filter as cnd_mf,
        generate_binary_structure as cnd_gen_struct,
    )

    im_cp = cp.asarray(im)
    marker_cp = cp.asarray(marker)
    if connectivity == "chessboard":
        se = cnd_gen_struct(im_cp.ndim, im_cp.ndim)
    elif connectivity == "taxicab":
        se = cnd_gen_struct(im_cp.ndim, 1)
    else:
        se = cnd_gen_struct(im_cp.ndim, im_cp.ndim)
    while True:
        temp = marker_cp.copy()
        marker_cp = cnd_mf(marker_cp, footprint=se)
        marker_cp = cp.minimum(marker_cp, im_cp)
        if cp.array_equal(marker_cp, temp):
            break
    return cp.asnumpy(marker_cp)


def suprec_cupy(im, marker, connectivity="chessboard"):
    """Morphological reconstruction by erosion (supremum), CuPy (GPU) version.

    GPU counterpart of :func:`suprec`. Runs on CuPy (``cupyx.scipy.ndimage``)
    and returns a NumPy array. ``cupy`` is imported lazily so that
    ``import pymiam`` keeps working without it installed.

    Parameters
    ----------
    im : ndarray
        Conditioning image (lower bound).
    marker : ndarray
        Marker image (must satisfy ``marker >= im``).
    connectivity : str, optional
        ``'chessboard'`` (default) or ``'taxicab'``.

    Returns
    -------
    ndarray
        Reconstructed image (NumPy).
    """
    import cupy as cp
    from cupyx.scipy.ndimage import (
        minimum_filter as cnd_mf,
        generate_binary_structure as cnd_gen_struct,
    )

    im_cp = cp.asarray(im)
    marker_cp = cp.asarray(marker)
    if connectivity == "chessboard":
        se = cnd_gen_struct(im_cp.ndim, im_cp.ndim)
    elif connectivity == "taxicab":
        se = cnd_gen_struct(im_cp.ndim, 1)
    else:
        se = cnd_gen_struct(im_cp.ndim, im_cp.ndim)
    while True:
        temp = marker_cp.copy()
        marker_cp = cnd_mf(marker_cp, footprint=se)
        marker_cp = cp.maximum(marker_cp, im_cp)
        if cp.array_equal(marker_cp, temp):
            break
    return cp.asnumpy(marker_cp)
