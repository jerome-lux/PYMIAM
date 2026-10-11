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
# Public API : opening / closing (scipy.ndimage parameter order)
# ---------------------------------------------------------------------------
def opening(input, footprint=None, output=None, mode="reflect", cval=0.0):
    """Grey-level opening: erosion followed by dilation.

    Parameters mirror ``scipy.ndimage.grey_opening`` exactly:
      * ``input``     : array_like image (binary or grayscale).
      * ``footprint`` : structuring element (default the all-ones 3x3[x3]).
      * ``output``    : optional array to receive the result.
      * ``mode``      : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'},
                        default ``'reflect'``.
      * ``cval``      : value used in ``'constant'`` mode, default ``0.0``.

    ``opening(input)`` is ``dilation(erosion(input))`` with the same
    ``footprint``, ``mode`` and ``cval`` -- the same composition scipy
    performs internally. Works for binary and grayscale images, in 2-D and
    3-D. Numba-accelerated via :func:`erosion` / :func:`dilation` when
    available, otherwise falls back to ``scipy.ndimage``.
    """
    input = np.asarray(input)
    ndim = input.ndim
    if footprint is None:
        footprint = _default_footprint(ndim)
    footprint = np.asanyarray(footprint) != 0
    if footprint.ndim != ndim:
        raise ValueError("footprint dimensionality does not match input")

    eroded = erosion(input, footprint=footprint, mode=mode, cval=cval)
    result = dilation(eroded, footprint=footprint, mode=mode, cval=cval)

    if output is not None:
        np.copyto(output, result)
        return output
    return result


def closing(input, footprint=None, output=None, mode="reflect", cval=0.0):
    """Grey-level closing: dilation followed by erosion.

    Parameters mirror ``scipy.ndimage.grey_closing`` exactly:
      * ``input``     : array_like image (binary or grayscale).
      * ``footprint`` : structuring element (default the all-ones 3x3[x3]).
      * ``output``    : optional array to receive the result.
      * ``mode``      : {'reflect', 'constant', 'nearest', 'mirror', 'wrap'},
                        default ``'reflect'``.
      * ``cval``      : value used in ``'constant'`` mode, default ``0.0``.

    ``closing(input)`` is ``erosion(dilation(input))`` with the same
    ``footprint``, ``mode`` and ``cval`` -- the same composition scipy
    performs internally. Works for binary and grayscale images, in 2-D and
    3-D. Numba-accelerated via :func:`dilation` / :func:`erosion` when
    available, otherwise falls back to ``scipy.ndimage``.
    """
    input = np.asarray(input)
    ndim = input.ndim
    if footprint is None:
        footprint = _default_footprint(ndim)
    footprint = np.asanyarray(footprint) != 0
    if footprint.ndim != ndim:
        raise ValueError("footprint dimensionality does not match input")

    dilated = dilation(input, footprint=footprint, mode=mode, cval=cval)
    result = erosion(dilated, footprint=footprint, mode=mode, cval=cval)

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
# Numba kernels : connected-component labeling (scipy.ndimage.label)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _uf_find(parent, i):
    """Union-find ``find`` with path halving."""
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True)
def _uf_union(parent, a, b):
    """Union-find ``union`` keeping the smallest root (so a component's
    root is the label of its first-encountered voxel)."""
    ra = _uf_find(parent, a)
    rb = _uf_find(parent, b)
    if ra == rb:
        return ra
    if ra > rb:
        ra, rb = rb, ra
    parent[rb] = ra
    return ra


@njit(cache=True)
def _past_neighbors(structure, strides):
    """Past neighbors of a symmetric ``structure`` (flat offset < 0 in
    the image scan), given the C-order ``strides`` of the image.

    Returns ``(offs, disp)``: ``offs`` the flat C-order offsets and
    ``disp`` the per-axis displacement of each neighbor (values in
    {-1, 0, +1}). The displacements are needed at runtime to reject
    neighbors that fall outside the image at a border: a negative flat
    offset alone can still wrap to the wrong voxel (e.g. the left
    neighbor of the first column is the last column of the previous
    row), so each axis is checked individually.
    """
    ndim = structure.ndim
    sstride = np.empty(ndim, np.int64)
    sstride[ndim - 1] = 1
    for ax in range(ndim - 2, -1, -1):
        sstride[ax] = sstride[ax + 1] * structure.shape[ax + 1]
    center = np.empty(ndim, np.int64)
    for ax in range(ndim):
        center[ax] = structure.shape[ax] // 2
    offs = np.empty(structure.size, np.int64)
    disp = np.empty((structure.size, ndim), np.int64)
    n = 0
    for idx in range(structure.size):
        if structure.flat[idx] == 0:
            continue
        off = 0
        for ax in range(ndim):
            j = (idx // sstride[ax]) % structure.shape[ax]
            d = j - center[ax]
            disp[n, ax] = d
            off += d * strides[ax]
        if off < 0:
            offs[n] = off
            n += 1
    return offs[:n], disp[:n, :]


@njit(cache=True)
def _label_impl(img, structure):
    """Single-pass connected components in C scan order, with a
    union-find over provisional labels.

    A new provisional label is created exactly at the first voxel of
    each component, so the components' roots (smallest provisional
    labels) are ordered by first encounter; the final relabeling maps
    them to 1..N in that order, which matches scipy.ndimage.label.
    Returns ``(labels, num_components)`` with int32 labels.
    """
    shape = img.shape
    ndim = img.ndim
    size = img.size
    strides = np.empty(ndim, np.int64)
    strides[ndim - 1] = 1
    for ax in range(ndim - 2, -1, -1):
        strides[ax] = strides[ax + 1] * shape[ax + 1]
    offs, disp = _past_neighbors(structure, strides)
    noffs = offs.shape[0]
    coord = np.empty(ndim, np.int64)

    labels = np.zeros(size, np.int32)
    parent = np.empty(size + 1, np.int64)
    next_label = 1
    for flat in range(size):
        if img.flat[flat] == 0:
            continue
        for ax in range(ndim):
            coord[ax] = (flat // strides[ax]) % shape[ax]
        root = -1
        for k in range(noffs):
            # the neighbor must exist in the image: a negative flat
            # offset alone can wrap to the wrong voxel at a border
            # (e.g. left of the first column), so every axis is checked
            valid = True
            for ax in range(ndim):
                d = disp[k, ax]
                if d < 0 and coord[ax] == 0:
                    valid = False
                    break
                if d > 0 and coord[ax] == shape[ax] - 1:
                    valid = False
                    break
            if not valid:
                continue
            l = labels[flat + offs[k]]
            if l > 0:
                if root < 0:
                    root = l
                else:
                    root = _uf_union(parent, root, l)
        if root < 0:
            parent[next_label] = next_label
            root = next_label
            next_label += 1
        labels[flat] = root

    # increasing root order == first-encounter order (see docstring)
    rootmap = np.zeros(next_label, np.int64)
    ncomp = 0
    for lid in range(1, next_label):
        if parent[lid] == lid:
            ncomp += 1
            rootmap[lid] = ncomp
    out = np.empty(size, np.int32)
    for flat in range(size):
        l = labels[flat]
        if l > 0:
            out[flat] = rootmap[_uf_find(parent, l)]
        else:
            out[flat] = 0
    return out.reshape(shape), ncomp


def label(input, structure=None):
    """Connected-component labeling of a binary image (Numba).

    Mirrors ``scipy.ndimage.label``: nonzero voxels are foreground, two
    foreground voxels belong to the same component when they are
    neighbors inside ``structure`` (which must be symmetric). Labels are
    assigned 1..N in the order the components are first encountered in
    C scan order, like scipy.

    Parameters
    ----------
    input : array_like
        Binary image (any dimensionality, 1-D to 3-D in practice).
    structure : ndarray, optional
        Symmetric binary structuring element (e.g. from
        ``scipy.ndimage.generate_binary_structure``). Default is the
        face-adjacent (taxicab) structure, as in scipy.

    Returns
    -------
    (labels, num_features)
        ``labels`` is an int32 array with 0 in the background and the
        component index (1-based) elsewhere; ``num_features`` the number
        of components.
    """
    input = np.asanyarray(input)
    if input.ndim == 0:
        raise ValueError("input must be at least 1-dimensional")
    if structure is None:
        structure = nd.generate_binary_structure(input.ndim, 1)
    structure = np.asanyarray(structure, dtype=np.bool_)
    if structure.ndim != input.ndim:
        raise ValueError("structure dimensionality does not match input")
    if not np.all(structure == structure[tuple(slice(None, None, -1)
                                                for _ in range(input.ndim))]):
        raise ValueError("structure must be symmetric")
    if not _HAS_NUMBA:
        return nd.label(input, structure=structure)
    return _label_impl(input, structure)


# ---------------------------------------------------------------------------
# Numba kernels : separable Gaussian filter (scipy.ndimage.gaussian_filter)
# ---------------------------------------------------------------------------
def _gauss_weights(sigma, truncate):
    """1-D Gaussian kernel, exactly as scipy.ndimage: half-width
    ``lw = int(truncate * sigma + 0.5)``, weights
    ``exp(-0.5 x^2 / sigma^2)`` normalized to sum to 1."""
    lw = int(truncate * sigma + 0.5)
    if lw == 0:
        return np.array([1.0])
    x = np.arange(-lw, lw + 1)
    w = np.exp(-0.5 / (sigma * sigma) * x ** 2)
    return w / w.sum()


@njit(cache=True, parallel=True)
def _gauss_axis(img, out, n_lines, n_after, block, n, s_ax, weights, c,
                mode, cval):
    """One 1-D Gaussian pass, applied to every line parallel to the axis.

    ``img``/``out`` are float32 C-order buffers; ``weights`` the symmetric
    1-D kernel (length ``2*c+1``); ``mode`` a boundary-mode code
    (see ``_MODE_*``).

    The array is viewed as ``n_lines`` independent 1-D lines of length
    ``n`` (the axis being filtered). Line ``L`` starts at flat offset
    ``base = (L // n_after) * block + (L - (L // n_after) * n_after)`` and
    runs with stride ``s_ax``. Iterating line-by-line (rather than over the
    flat voxel index) keeps each line's working set in cache and moves the
    index decomposition from per-voxel to per-line.

    Within a line, the accumulation reproduces scipy's symmetric-kernel
    ordering (center term first, then folded left/right pairs in increasing
    offset order). The interior voxels -- those whose ``c``-neighbourhood is
    fully in-bounds -- skip the boundary checks entirely; only the first/last
    ``c`` voxels of a line take the branchy path.
    """
    const = (mode == _MODE_CONSTANT)
    n_left = c if c < n else n
    n_right = c if c < n else n
    for L in prange(n_lines):
        ib = L // n_after
        ia = L - ib * n_after
        base = ib * block + ia
        if n_left + n_right >= n:
            # line shorter than the kernel: every voxel touches a boundary
            for t in range(n):
                acc = img.flat[base + t * s_ax] * weights[c]
                for k in range(c):
                    off = 1 + k
                    w = weights[c - off]
                    tl = t - off
                    tr = t + off
                    if const and tl < 0:
                        vl = cval
                    else:
                        vl = img.flat[base + _b_idx(tl, n, mode) * s_ax]
                    if const and tr >= n:
                        vr = cval
                    else:
                        vr = img.flat[base + _b_idx(tr, n, mode) * s_ax]
                    acc += (vl + vr) * w
                out.flat[base + t * s_ax] = acc
        else:
            # left boundary (t < c)
            for t in range(n_left):
                acc = img.flat[base + t * s_ax] * weights[c]
                for k in range(c):
                    off = 1 + k
                    w = weights[c - off]
                    tl = t - off
                    tr = t + off
                    if const and tl < 0:
                        vl = cval
                    else:
                        vl = img.flat[base + _b_idx(tl, n, mode) * s_ax]
                    if const and tr >= n:
                        vr = cval
                    else:
                        vr = img.flat[base + _b_idx(tr, n, mode) * s_ax]
                    acc += (vl + vr) * w
                out.flat[base + t * s_ax] = acc
            # interior (c <= t < n-c): full neighbourhood in-bounds
            for t in range(n_left, n - n_right):
                acc = img.flat[base + t * s_ax] * weights[c]
                for k in range(c):
                    off = 1 + k
                    w = weights[c - off]
                    acc += ((img.flat[base + (t - off) * s_ax]
                             + img.flat[base + (t + off) * s_ax]) * w)
                out.flat[base + t * s_ax] = acc
            # right boundary (t >= n-c)
            for t in range(n - n_right, n):
                acc = img.flat[base + t * s_ax] * weights[c]
                for k in range(c):
                    off = 1 + k
                    w = weights[c - off]
                    tl = t - off
                    tr = t + off
                    if const and tl < 0:
                        vl = cval
                    else:
                        vl = img.flat[base + _b_idx(tl, n, mode) * s_ax]
                    if const and tr >= n:
                        vr = cval
                    else:
                        vr = img.flat[base + _b_idx(tr, n, mode) * s_ax]
                    acc += (vl + vr) * w
                out.flat[base + t * s_ax] = acc


def gaussian_filter(input, sigma=1.0, mode="reflect", cval=0.0, truncate=4.0):
    """Separable Gaussian smoothing (Numba, single precision).

    Mirrors ``scipy.ndimage.gaussian_filter``: one pass per axis in
    axis order, ``sigma`` a scalar or a per-axis sequence, axes with
    ``sigma <= 1e-15`` skipped, and the result cast back to the input
    dtype (so integer inputs come back truncated, like scipy).

    The filtering is done in ``float32`` rather than double precision.
    For image data this is well within the output quantum (a 9-tap
    weighted average of uint8 values accumulates ~0.01 float32 error,
    far below one grey level) while halving both the working-memory
    footprint and the memory traffic of an otherwise bandwidth-bound
    kernel. The cost is that the result is no longer bit-identical to
    ``scipy.ndimage.gaussian_filter`` (which runs in double); it agrees
    to within a few ULPs of the output dtype.

    Parameters
    ----------
    input : array_like
        Image to smooth (1-D to N-D).
    sigma : float or sequence of floats
        Standard deviation, scalar or one per axis (default 1.0).
    mode : str, optional
        Boundary mode, one of {'reflect', 'constant', 'nearest',
        'mirror', 'wrap'} (default 'reflect', as in scipy).
    cval : float, optional
        Fill value in 'constant' mode (default 0.0).
    truncate : float, optional
        Kernel half-width in standard deviations (default 4.0, as in
        scipy: ``lw = int(truncate * sigma + 0.5)``).

    Returns
    -------
    ndarray
        Smoothed image, same shape and dtype as ``input``.
    """
    input = np.asanyarray(input)
    if input.ndim == 0:
        raise ValueError("input must be at least 1-dimensional")
    sigmas = np.atleast_1d(np.asarray(sigma, dtype=np.float64)).ravel()
    if sigmas.size == 1 and input.ndim > 1:
        sigmas = np.full(input.ndim, sigmas[0])
    if sigmas.size != input.ndim:
        raise ValueError(
            "sigma must be a scalar or have one entry per axis "
            "(got %d for %d)" % (sigmas.size, input.ndim))
    if not np.all(sigmas >= 0):
        raise ValueError("sigma must be non-negative")
    if not truncate > 0:
        raise ValueError("truncate must be > 0")
    mode_c = _resolve_mode(mode)
    out_dtype = input.dtype

    # Full identity (every axis skipped): return the input verbatim so that
    # ``gaussian_filter(x, 0) is x`` holds exactly, independent of precision.
    if np.all(sigmas <= 1e-15):
        return np.array(input, dtype=out_dtype)

    work = np.array(input, dtype=np.float32, order="C")
    if work.size == 0:
        return work.astype(out_dtype)
    buffer = np.empty_like(work)
    size = work.size
    stride = np.empty(input.ndim, np.int64)
    stride[-1] = 1
    for ax in range(input.ndim - 2, -1, -1):
        stride[ax] = stride[ax + 1] * input.shape[ax + 1]
    # n_after[ax] = product of the dims after ``ax`` (used to recover a
    # line's starting flat offset from its line index).
    n_after = np.empty(input.ndim, np.int64)
    n_after[-1] = 1
    for ax in range(input.ndim - 2, -1, -1):
        n_after[ax] = n_after[ax + 1] * input.shape[ax + 1]

    # Lossy (integer) output dtypes: round to the output dtype after each
    # axis pass, as scipy does, so multi-pass results stay within one
    # output-ULP of scipy. Float outputs keep full float32 precision.
    lossy = (out_dtype != np.dtype(np.float32)
             and out_dtype != np.dtype(np.float64))

    for ax in range(input.ndim):
        s = float(sigmas[ax])
        if s <= 1e-15:
            continue
        w64 = _gauss_weights(s, float(truncate))
        if w64.size == 1:
            continue
        c = w64.shape[0] // 2
        n = input.shape[ax]
        s_ax = int(stride[ax])
        block = n * s_ax
        _gauss_axis(work, buffer, size // n, int(n_after[ax]), block, n,
                    s_ax, w64.astype(np.float32), c, mode_c, float(cval))
        if lossy:
            buffer = buffer.astype(out_dtype).astype(np.float32)
        work, buffer = buffer, work

    return work.astype(out_dtype)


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
